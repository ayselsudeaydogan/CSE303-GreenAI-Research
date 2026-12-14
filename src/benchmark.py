"""Run one isolated IMDb fine-tuning and inference experiment."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime
import random
import resource
import subprocess
import threading
from time import perf_counter, time
import traceback

import numpy as np
import psutil
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.energy import Battery, integrate, integrate_soc
from src.splits import fingerprint, isolated_training_pool, ordered_indices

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
    raw = tokenizer(selected, padding=False, truncation=False, verbose=False)['input_ids']
    return dict(encoded), np.fromiter(map(len, raw), dtype=np.int32, count=len(selected))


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


class SoCPower:
    def __init__(self, root, executable, interval):
        self.root = root
        self.executable = executable
        self.interval = interval
        self.samples = []
        self.error = None
        self.ready = threading.Event()

    def __enter__(self):
        self.stderr = (self.root / 'soc_sampler.log').open('x')
        self.process = subprocess.Popen([self.executable, '-i', str(round(self.interval * 1_000)), 'pipe'],
                                        stdout=subprocess.PIPE, stderr=self.stderr, text=True, bufsize=1)
        self.thread = threading.Thread(target=self.collect, daemon=True)
        self.thread.start()
        if not self.ready.wait(8) or self.error:
            self.__exit__()
            raise RuntimeError(f'SoC telemetry unavailable: {self.error}')
        return self

    def __exit__(self, *args):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.thread.join()
        self.process.stdout.close()
        self.stderr.close()

    def collect(self):
        try:
            with (self.root / 'soc_power.jsonl').open('x', buffering=1) as log:
                for line in self.process.stdout:
                    arrival = perf_counter()
                    wall = time()
                    reading = json.loads(line)
                    source_wall = datetime.fromisoformat(reading['timestamp']).timestamp()
                    sample = {'t': arrival - (wall - source_wall), 'arrival_t': arrival, 'reading': reading}
                    if (self.samples and sample['t'] <= self.samples[-1]['t']) or abs(wall - source_wall) > 2:
                        raise ValueError('SoC timestamps non-monotonic or delayed')
                    log.write(json.dumps(sample) + '\n')
                    self.samples.append(sample)
                    if len(self.samples) >= 2:
                        self.ready.set()
        except Exception as error:
            self.error = error
            self.ready.set()

    def phase(self, start, end):
        deadline = perf_counter() + 2
        while self.samples[-1]['t'] <= end and perf_counter() < deadline and not self.error:
            threading.Event().wait(0.02)
        return integrate_soc(self.samples, start, end, self.interval)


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
                    sample['swap_used_bytes'] = psutil.swap_memory().used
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

    def phase(self, name, work, root, soc):
        synchronize(self.device)
        with (root / 'phase_events.jsonl').open('a') as handle:
            handle.write(json.dumps({'event': 'starting', 'phase': name, 't': perf_counter()}) + '\n')
        baseline = psutil.Process().memory_info().rss
        start = perf_counter()
        try:
            result = work()
            synchronize(self.device)
        finally:
            end = perf_counter()
            with (root / 'phase_events.jsonl').open('a') as handle:
                handle.write(json.dumps({'event': 'bounds', 'phase': name, 'start': start, 'end': end}) + '\n')
        rss_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Allow one bracketing battery sample after the synchronized boundary.
        deadline = perf_counter() + max(2, 4 * self.interval)
        while self.samples[-1]['t'] <= end and perf_counter() < deadline and not self.error:
            self.stop.wait(0.01)
        within = [s for s in self.samples if start <= s['t'] <= end]
        peaks = {f'peak_sampled_{key}': max((s[key] for s in within if key in s), default=None)
                 for key in ('rss_bytes', 'mps_tensor_bytes', 'mps_driver_bytes')}
        return result, {'seconds': end - start, 'start': start, 'end': end, **peaks,
                        'baseline_rss_bytes': baseline,
                        'peak_swap_used_bytes': max((s['swap_used_bytes'] for s in within), default=None),
                        'power_states': sorted({str((s.get('ExternalConnected'), s.get('IsCharging')))
                                                for s in within}),
                        'soc_energy': soc.phase(start, end),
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_norm_cap'], foreach=False)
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
            cpu_outputs = (logits.cpu(), logits.argmax(dim=-1).cpu())
            if rounds == 0:
                predictions.append(cpu_outputs)
        rounds += 1
        synchronize(cfg['device'])
        if perf_counter() - started >= minimum_seconds:
            break
    return (torch.cat([part[0] for part in predictions]),
            torch.cat([part[1] for part in predictions])), rounds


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
    test_text, test_labels = read_split('test')
    pool, train_hashes, test_hashes, isolation = isolated_training_pool(train_text, train_labels, test_text)
    reserved = ordered_indices(train_labels, cfg['split_seed'], pool)[:cfg['heldout_size']]
    available = pool[~np.isin(pool, reserved)]
    membership_seed = cfg['membership_seed']
    selected = ordered_indices(train_labels, membership_seed, available)[:args.size]
    if len(selected) != args.size or args.size % 2 or cfg['heldout_size'] % 2:
        raise ValueError('Training and holdout sizes must be even and fit within their official split')
    if cfg['eval_partition'] == 'pilot_validation':
        eval_text, eval_labels, eval_indices = train_text, train_labels, reserved
        eval_hashes = train_hashes
    elif cfg['eval_partition'] == 'test':
        eval_text, eval_labels = test_text, test_labels
        eval_indices = ordered_indices(eval_labels, cfg['split_seed'])[:cfg['eval_count']]
        eval_hashes = test_hashes
    else:
        raise ValueError('Unknown evaluation partition')
    np.savez_compressed(root / 'split_indices.npz', train=selected, evaluate=eval_indices,
                        train_labels=train_labels[selected], evaluation_labels=eval_labels[eval_indices],
                        train_text_sha256=train_hashes[selected], evaluate_text_sha256=eval_hashes[eval_indices])
    tokenizer = AutoTokenizer.from_pretrained(ROOT / args.model, local_files_only=True)
    encoded, training_lengths = encode(tokenizer, train_text, train_labels, selected, cfg['max_length'])
    evaluation, eval_lengths = encode(tokenizer, eval_text, eval_labels, eval_indices, cfg['max_length'])
    np.savez_compressed(root / 'token_lengths.npz', train_original=training_lengths, evaluate_original=eval_lengths,
                        train_used=encoded['attention_mask'].sum(1).numpy(),
                        evaluate_used=evaluation['attention_mask'].sum(1).numpy())
    del eval_text, test_text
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
               'phases': {}, 'training_completed': False, 'status': 'running',
               'split': {'isolation': isolation, 'train_index_sha256': fingerprint(selected),
                         'evaluation_index_sha256': fingerprint(eval_indices),
                         'evaluation_distinct_texts': len(np.unique(eval_hashes[eval_indices]))}}
    output = root / 'result.json'
    store(output, results)
    with Sampler(root, device, cfg['battery_interval_seconds']) as sampler, SoCPower(
        root, cfg['soc_executable'], cfg['soc_interval_seconds']
    ) as soc:
        # Measure a quiet pre-window, independent of the downstream phase estimates.
        quiet_start = perf_counter()
        sampler.stop.wait(cfg['idle_seconds'])
        quiet_end = perf_counter()
        results['pre_train_idle_soc'] = soc.phase(quiet_start, quiet_end)
        train_mask = encoded['attention_mask']
        tracked = {name: param for name, param in model.named_parameters()
                   if name == 'classifier.weight' or name.endswith('word_embeddings.weight')}
        tracked_before = {name: param.detach()[:1024].cpu().clone() for name, param in tracked.items()}
        losses, phase = sampler.phase('train', lambda: train(model, optimizer, encoded, cfg, args.seed), root, soc)
        deltas = {name: float((param.detach()[:1024].cpu() - tracked_before[name]).abs().max())
                  for name, param in tracked.items()}
        if len(deltas) != 2 or any(not np.isfinite(delta) or delta <= 0 for delta in deltas.values()):
            raise ValueError(f'Fine-tuning could not demonstrate both encoder and classifier updates: {deltas}')
        results['verified_weight_update_max_abs_delta'] = deltas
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
            warm_encoded, _ = encode(tokenizer, train_text, train_labels, selected[:warmup], cfg['max_length'])
            predict(model, warm_encoded, cfg, len(warm_encoded['labels']))
            del warm_encoded
        infer_sizes = cfg['inference_sizes'] if args.size == max(cfg['sizes']) else []
        requests = [('evaluate', len(eval_indices), cfg['min_inference_seconds'])]
        requests += [(f'inference_{size}', size, cfg['min_inference_seconds']) for size in infer_sizes]
        for name, size, minimum in requests:
            if not 0 < size <= len(eval_indices):
                raise ValueError(f'Invalid inference size {size}')
            ((logits, predictions), rounds), phase = sampler.phase(
                name, lambda: predict(model, evaluation, cfg, size, minimum), root, soc)
            mask = evaluation['attention_mask'][:size]
            results['phases'][name] = {**phase, 'examples': size * rounds, 'repeats_in_window': rounds,
                                       'nonpadding_tokens': int(mask.sum()) * rounds,
                                       'padded_tokens': mask.numel() * rounds}
            if name == 'evaluate':
                scores = logits.cpu().numpy()
                if not np.isfinite(scores).all():
                    raise ValueError('Nonfinite evaluation logits')
                labels = eval_labels[eval_indices]
                preds = predictions.numpy()
                if not np.array_equal(preds, scores.argmax(axis=1)):
                    raise ValueError('Device and host predictions disagree')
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
                                            'python_torch': torch.__version__,
                                            'code_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                                            for path in sorted(Path('src').glob('*.py'))}})
    try:
        run(args, cfg, args.output)
    except BaseException:
        (args.output / 'failure.txt').write_text(traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
