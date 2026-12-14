"""Run the locked sequence-length study in randomized model/seed blocks."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design', type=Path, default=Path('configs/sequence_design.json'))
    parser.add_argument('--output-root', type=Path, default=Path('results/raw'))
    args = parser.parse_args()
    design = json.loads(args.design.read_text())
    args.output_root.mkdir(parents=True, exist_ok=True)
    order_path = args.output_root / 'sequence_design.json'
    with (args.output_root / '.sequence.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('A sequence study already holds this output root')
        if order_path.exists() and order_path.read_bytes() != args.design.read_bytes():
            parser.error('The recorded sequence study uses a different order')
        if not order_path.exists():
            order_path.write_bytes(args.design.read_bytes())
        status = 0
        with (args.output_root / 'sequence_scheduler.jsonl').open('a', buffering=1) as events:
            for index, cell in enumerate(design['cells'], 1):
                command = [sys.executable, '-m', 'experiments.run_matrix', cell['config'],
                           '--output-root', str(args.output_root), '--seed', str(cell['seed']), '--model', cell['model']]
                print(json.dumps({'event': 'dispatch', 'index': index, **cell,
                                  'utc': datetime.now(timezone.utc).isoformat()}), file=events)
                result = subprocess.run(command, check=False)
                print(json.dumps({'event': 'return', 'index': index, 'returncode': result.returncode,
                                  'utc': datetime.now(timezone.utc).isoformat()}), file=events)
                if result.returncode == 2:
                    return 2
                status |= bool(result.returncode)
        return int(status)


if __name__ == '__main__':
    raise SystemExit(main())
