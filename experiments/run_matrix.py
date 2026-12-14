"""Run model/size pairs in fresh processes, sequentially in seed blocks."""
import argparse
import fcntl
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from zoneinfo import ZoneInfo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--output-root', type=Path, default=Path('results/raw'))
    parser.add_argument('--keep-going', action='store_true')
    parser.add_argument('--worker', default='src.benchmark')
    parser.add_argument('--seed', type=int, help='Limit work to one seed already declared in the config')
    parser.add_argument('--model', help='Limit work to one model already declared in the config')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if args.seed is not None and args.seed not in cfg['seeds']:
        parser.error('Seed is outside the immutable config')
    if args.model is not None and args.model not in cfg['models']:
        parser.error('Model is outside the immutable config')
    digest = hashlib.sha256(args.config.read_bytes()).hexdigest()
    args.output_root.mkdir(parents=True, exist_ok=True)
    lock = (args.output_root / '.benchmark.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error('Another benchmark is already using this results directory')
    group = args.output_root / cfg['name']
    group.mkdir(exist_ok=True)
    snapshot = group / 'config.json'
    if snapshot.exists() and snapshot.read_bytes() != args.config.read_bytes():
        parser.error('This matrix name already has a different immutable config')
    if not snapshot.exists():
        shutil.copyfile(args.config, snapshot)
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
               PYTHONUNBUFFERED='1', HF_HOME=str(Path('.cache/hf').resolve()), PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTORCH_ENABLE_MPS_FALLBACK', None)
    std = group / 'scheduler.jsonl'
    battery_floor = cfg.get('battery_floor_percent')
    supply = cfg.get('power_supply', 'battery' if battery_floor is not None else None)
    if supply is not None:
        sys.path.insert(0, str(Path.cwd()))
        from src.energy import Battery
        battery = Battery()
    failures = 0
    seeds = [args.seed] if args.seed is not None else cfg['seeds']
    models = [args.model] if args.model is not None else cfg['models']
    for seed in seeds:
        pairs = list(itertools.product(models, cfg['sizes']))
        random.Random(seed).shuffle(pairs)
        for model, size in pairs:
            key = f'{model}-n{size}-seed{seed}'
            attempts = sorted(group.glob(f'{key}-attempt*'))
            if any((attempt / 'result.json').exists() and not (attempt / 'power_invalid.json').exists()
                   and json.loads((attempt / 'result.json').read_text()).get('status') == 'complete'
                   and json.loads((attempt / 'provenance.json').read_text())['config_sha256'] == digest
                   for attempt in attempts):
                continue
            if supply is not None:
                status = battery.sample()
                wrong_supply = status.get('ExternalConnected') is not (supply == 'external')
                at_floor = battery_floor is not None and status.get('CurrentCapacity', 0) < battery_floor
                if wrong_supply or at_floor or (supply == 'battery' and status.get('IsCharging') is not False):
                    event = {'event': 'power_hold', 'next': key, 'battery': status}
                    with std.open('a') as log:
                        log.write(json.dumps(event) + '\n')
                    print(json.dumps(event), flush=True)
                    battery.close()
                    return 2
            output = group / f'{key}-attempt{len(attempts) + 1}'
            output.mkdir()
            command = [sys.executable, '-m', args.worker, '--config', str(snapshot), '--model', model,
                       '--size', str(size), '--seed', str(seed), '--output', str(output)]
            for event in ('start', 'finish'):
                timestamp = datetime.now(timezone.utc).astimezone(ZoneInfo('Europe/Istanbul')).isoformat()
                entry = {'event': event, 'time': timestamp, 'model': model, 'size': size, 'seed': seed,
                         'output': str(output)}
                if event == 'finish':
                    entry['returncode'] = returncode
                with std.open('a') as log:
                    log.write(json.dumps(entry) + '\n')
                print(json.dumps(entry), flush=True)
                if event == 'start':
                    with (output / 'worker.log').open('x') as log:
                        completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
                    returncode = completed.returncode
                    if returncode == 0 and supply is not None:
                        rows = [json.loads(line) for line in (output / 'telemetry.jsonl').read_text().splitlines()]
                        wrong = [row for row in rows
                                 if row.get('ExternalConnected') is not (supply == 'external')
                                 or (supply == 'battery' and row.get('IsCharging') is not False)]
                        if wrong:
                            (output / 'power_invalid.json').write_text(json.dumps(
                                {'expected_supply': supply, 'invalid_samples': len(wrong), 'examples': wrong[:5]},
                                indent=2) + '\n')
                            returncode = 3
            if returncode != 0:
                failures += 1
                if not args.keep_going:
                    return 1
    if supply is not None:
        battery.close()
    return int(failures > 0)


if __name__ == '__main__':
    raise SystemExit(main())
