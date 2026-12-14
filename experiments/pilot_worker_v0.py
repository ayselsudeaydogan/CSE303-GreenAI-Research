"""Run one isolated IMDb fine-tuning and inference experiment."""
import argparse
import gc
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import resource
import threading
from time import perf_counter, time
import traceback

import numpy as np
import psutil
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.energy import Battery, integrate

ROOT = Path('.cache/assets')


def stratified_order(labels, seed, excluded=()):
    rng = np.random.default_rng(seed)
    available = np.ones(len(labels), dtype=bool)
    available[list(excluded)] = False
    classes = [rng.permutation(np.flatnonzero((labels == label) & available)) for label in (0, 1)]
    if len(classes[0]) != len(classes[1]):
        raise ValueError('Expected balanced binary classes')
    return np.column_stack(classes).ravel()


def read_split(name):
    split = pq.read_table(ROOT / 'imdb' / 'plain_text' / f'{name}-00000-of-00001.parquet')
    labels = np.array(split['label'].to_numpy(), dtype=np.int64)
    if len(labels) != 25_000 or np.bincount(labels).tolist() != [12_500, 12_500]:
        raise ValueError(f'Unexpected IMDB {name} split')
    return split['text'], labels


def encode(tokenizer, texts, labels, indices, length):
    selected = texts.take(indices).to_pylist()
    encoded = tokenizer(selected, padding='max_length', truncation=True, max_length=length,
                        return_tensors='pt')
    encoded['labels'] = torch.as_tensor(labels[indices])
    return dict(encoded)


def batches(encoded, order, batch_size, device):
    for indices in order.split(batch_size):
        yield {name: values.index_select(0, indices).to(device) for name, values in encoded.items()}


def classification(labels, preds):
    tn, fp, fn, tp = np.bincount(2 * labels + preds, minlength=4).tolist()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {'accuracy': (tp + tn) / len(labels), 'precision': precision, 'recall': recall,
            'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp}


def store(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


class Sampler:
    def __init__(self, root, device, interval):
        self.path = root / 'telemetry.jsonl'
        self.device = device
        self.interval = interval
        self.samples = []
        self.stop = threading.Event()
        self.ready = threading.Event()
        self.thread = threading.Thread(target=self.collect, daemon=True)
        self.error = None

    def __enter__(self):
        self.thread.start()
        if not self.ready.wait(10) or self.error:
            self.stop.set()
            raise RuntimeError(f'Telemetry thread unavailable: {self.error}')
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()
        if self.error and not args[0]:
            raise RuntimeError(f'Telemetry collection failed: {self.error}')

    def collect(self):
        battery = None
        try:
            try:
                battery = Battery()
            except (OSError, TypeError) as error:
                self.error_message = str(error)
            process = psutil.Process()
            with self.path.open('x', buffering=1) as handle:
                while not self.stop.is_set():
                    sample = battery.sample() if battery else {'t': perf_counter(), 'error': self.error_message}
                    sample['rss_bytes'] = process.memory_info().rss
                    if self.device == 'mps':
                        sample['mps_tensor_bytes'] = torch.mps.current_allocated_memory()
                        sample['mps_driver_bytes'] = torch.mps.driver_allocated_memory()
                    self.samples.append(sample)
                    handle.write(json.dumps(sample) + '\n')
                    self.ready.set()
                    self.stop.wait(self.interval)
        except Exception as error:
            self.error = error
            self.ready.set()
        finally:
            if battery:
                battery.close()

    def phase(self, name, work, root):
        synchronize(self.device)
        start = perf_counter()
        with (root / 'phase_events.jsonl').open('a') as handle:
            handle.write(json.dumps({'event': 'start', 'phase': name, 't': start}) + '\n')
        result = work()
        synchronize(self.device)
        end = perf_counter()
        rss_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        with (root / 'phase_events.jsonl').open('a') as handle:
            handle.write(json.dumps({'event': 'end', 'phase': name, 't': end}) + '\n')
        # Allow one bracketing battery sample after the synchronized boundary.
        deadline = perf_counter() + max(2, 4 * self.interval)
        while self.samples[-1]['t'] <= end and perf_counter() < deadline and not self.error:
            self.stop.wait(0.01)
        within = [s for s in self.samples if start <= s['t'] <= end]
        peaks = {f'peak_sampled_{key}': max((s[key] for s in within if key in s), default=None)
                 for key in ('rss_bytes', 'mps_tensor_bytes', 'mps_driver_bytes')}
        return result, {'seconds': end - start, 'start': start, 'end': end, **peaks,
                        'process_lifetime_peak_rss_bytes': rss_peak,
                        'battery_discharge': integrate(self.samples, start, end)}


def synchronize(device):
    if device == 'mps':
        torch.mps.synchronize()


def train(model, optimizer, encoded, cfg, seed):
    shuffle = torch.Generator().manual_seed(seed)
    losses = []
    model.train()
    for _ in range(cfg['epochs']):
        ordering = torch.randperm(len(encoded['labels']), generator=shuffle)
        for batch in batches(encoded, ordering, cfg['train_batch'], cfg['device']):
            optimizer.zero_grad(set_to_none=True)
            output = model(**batch)
            output.loss.backward()
            optimizer.step()
            losses.append(output.loss.detach())
    return losses


@torch.inference_mode()
def predict(model, encoded, cfg, limit, minimum_seconds=0):
    predictions = []
    rounds = 0
    started = perf_counter()
    ordering = torch.arange(limit)
    while True:
        for batch in batches(encoded, ordering, cfg['eval_batch'], cfg['device']):
            batch.pop('labels')
            logits = model(**batch).logits
            if rounds == 0:
                predictions.append(logits)
        rounds += 1
        synchronize(cfg['device'])
        if perf_counter() - started >= minimum_seconds:
            break
    return torch.cat(predictions), rounds


def run(args, cfg, root):
    device = cfg['device']
    if device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable on this worker')
    torch.set_num_threads(cfg['cpu_threads'])
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    train_text, train_labels = read_split('train')
    reserved = stratified_order(train_labels, cfg['split_seed'])[:cfg['heldout_size']]
    selected = stratified_order(train_labels, args.seed, reserved)[:args.size]
    if len(selected) != args.size or args.size % 2 or cfg['heldout_size'] % 2:
        raise ValueError('Training and holdout sizes must be even and fit within their official split')
    if cfg['eval_partition'] == 'pilot_validation':
        eval_text, eval_labels, eval_indices = train_text, train_labels, reserved
    elif cfg['eval_partition'] == 'test':
        eval_text, eval_labels = read_split('test')
        eval_indices = stratified_order(eval_labels, cfg['split_seed'])
    else:
        raise ValueError('Unknown evaluation partition')
    np.savez_compressed(root / 'split_indices.npz', train=selected, evaluate=eval_indices)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / args.model, local_files_only=True)
    encoded = encode(tokenizer, train_text, train_labels, selected, cfg['max_length'])
    evaluation = encode(tokenizer, eval_text, eval_labels, eval_indices, cfg['max_length'])
    del train_text, eval_text
    model, loading = AutoModelForSequenceClassification.from_pretrained(
        ROOT / args.model, num_labels=2, local_files_only=True, attn_implementation='eager',
        output_loading_info=True)
    if (not loading['missing_keys'] or any(not key.startswith(('classifier.', 'pre_classifier.'))
                                           for key in loading['missing_keys'])
            or loading['mismatched_keys'] or loading.get('error_msgs')):
        raise ValueError(f'Checkpoint did not initialize the expected base and fresh task head: {loading}')
    model.to(device)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'],
                                  foreach=False, fused=False)
    results = {'config': cfg, 'model': args.model, 'size': args.size, 'seed': args.seed, 'device': device,
               'parameters': parameters, 'trainable_parameters': trainable, 'model_config': model.config.to_dict(),
               'checkpoint_loading': loading, 'pid': os.getpid(), 'started_unix': time(),
               'phases': {}, 'training_completed': False, 'status': 'running'}
    output = root / 'result.json'
    store(output, results)
    with Sampler(root, device, cfg['battery_interval_seconds']) as sampler:
        # A pre-train baseline also primes the battery service and sampler.
        sampler.stop.wait(5.5)
        end = perf_counter()
        results['pre_train_idle_battery'] = integrate(sampler.samples, end - 5.3, sampler.samples[-1]['t'] - .001)
        train_mask = encoded['attention_mask']
        losses, phase = sampler.phase('train', lambda: train(model, optimizer, encoded, cfg, args.seed), root)
        loss_values = torch.stack(losses).cpu().numpy()
        np.save(root / 'train_losses.npy', loss_values)
        if not np.isfinite(loss_values).all():
            raise ValueError('Nonfinite training loss')
        results['phases']['train'] = {**phase, 'examples': len(selected) * cfg['epochs'],
                                      'nonpadding_tokens': int(train_mask.sum()) * cfg['epochs'],
                                      'padded_tokens': train_mask.numel() * cfg['epochs'], 'steps': len(losses)}
        results['training_completed'] = True
        store(output, results)
        del optimizer, losses, encoded, train_mask
        model.zero_grad(set_to_none=True)
        gc.collect()
        if device == 'mps':
            torch.mps.empty_cache()
        model.eval()
        warmup = min(len(eval_indices), cfg['warmup_batches'] * cfg['eval_batch'])
        if warmup:
            # Use reviews from the fit to warm inference without touching official test data.
            warm_text, warm_labels = read_split('train')
            warm_encoded = encode(tokenizer, warm_text, warm_labels, selected[:warmup], cfg['max_length'])
            predict(model, warm_encoded, cfg, len(warm_encoded['labels']))
            del warm_text, warm_encoded
        infer_sizes = cfg['inference_sizes'] if args.size == max(cfg['sizes']) else []
        requests = [('evaluate', len(eval_indices), 0)]
        requests += [(f'inference_{size}', size, cfg['min_inference_seconds']) for size in infer_sizes]
        for name, size, minimum in requests:
            if not 0 < size <= len(eval_indices):
                raise ValueError(f'Invalid inference size {size}')
            (logits, rounds), phase = sampler.phase(name, lambda: predict(model, evaluation, cfg, size, minimum), root)
            mask = evaluation['attention_mask'][:size]
            results['phases'][name] = {**phase, 'examples': size * rounds, 'repeats_in_window': rounds,
                                       'nonpadding_tokens': int(mask.sum()) * rounds,
                                       'padded_tokens': mask.numel() * rounds}
            if name == 'evaluate':
                scores = logits.cpu().numpy()
                if not np.isfinite(scores).all():
                    raise ValueError('Nonfinite evaluation logits')
                labels = eval_labels[eval_indices]
                preds = scores.argmax(axis=1)
                results['metrics'] = classification(labels, preds)
                np.savez_compressed(root / 'predictions.npz', indices=eval_indices, labels=labels, logits=scores)
            store(output, results)
    results['status'] = 'complete'
    store(output, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--size', type=int, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(args.config.read_text())
    manifest = json.loads(Path('configs/assets.json').read_text())
    store(args.output / 'provenance.json', {'config_sha256': hashlib.sha256(args.config.read_bytes()).hexdigest(),
                                            'checkpoint': manifest[args.model], 'dataset': manifest['imdb'],
                                            'python_torch': torch.__version__})
    try:
        run(args, cfg, args.output)
    except BaseException:
        (args.output / 'failure.txt').write_text(traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
