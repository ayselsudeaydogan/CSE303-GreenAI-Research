"""Snapshot reproducibility information without local identifiers."""
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
from datetime import datetime
from zoneinfo import ZoneInfo

import torch
from src.energy import Battery


def command(*args):
    return subprocess.run(args, capture_output=True, text=True).stdout.strip()


def main():
    detail = command('system_profiler', 'SPHardwareDataType', 'SPDisplaysDataType')
    permitted = ('Model Name:', 'Model Identifier:', 'Chip:', 'Total Number of Cores:', 'Memory:',
                 'Chipset Model:', 'Metal:')
    battery = Battery()
    disk = shutil.disk_usage('.')
    snapshot = {'collected': datetime.now(ZoneInfo('Europe/Istanbul')).isoformat(),
                'hardware': [line.strip() for line in detail.splitlines() if line.strip().startswith(permitted)],
                'macos': command('sw_vers'), 'architecture': platform.machine(),
                'bytes_workspace_disk_free': disk.free, 'python': platform.python_version(),
                'versions': {name: importlib.metadata.version(name) for name in
                             ('torch', 'transformers', 'numpy', 'pyarrow', 'psutil', 'matplotlib',
                              'tokenizers', 'safetensors', 'sentencepiece')},
                'mps_build': torch.backends.mps.is_built(), 'mps_available': torch.backends.mps.is_available(),
                'mps_fallback_env': os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK'),
                'macmon': command('.cache/macmon/macmon', '--version'),
                'battery_iokit': battery.sample(),
                'powermetrics_access': 'requires superuser, non-interactive sudo requires a password'}
    battery.close()
    if snapshot['mps_available']:
        snapshot['mps_recommended_max_bytes'] = torch.mps.recommended_max_memory()
    print(json.dumps(snapshot, indent=2))


if __name__ == '__main__':
    main()
