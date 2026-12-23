"""Train the CHM-VN streaming model on volume sequences.

Example:
    python train_streaming_chm.py --config configs/streaming_chm.yaml --device cuda
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
_SRC = _ROOT / 'src'
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from streaming_chm.config import DEFAULT_CONFIG, load_config  # noqa: E402
from streaming_chm.training import run_train  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Train the streaming CHM-VN model on volume sequences')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG, help='YAML config path')
    parser.add_argument('--set', dest='overrides', action='append', default=[], metavar='KEY=VALUE',
                        help='Override any config field, e.g. --set model.use_chm=false')
    parser.add_argument('--device', type=str, default=None, help='Shortcut for --set trainer.device=...')
    parser.add_argument('--data-root', type=str, default=None, help='Shortcut for --set data.root=...')
    parser.add_argument('--output-dir', type=str, default=None, help='Shortcut for --set trainer.output_dir=...')
    parser.add_argument('--epochs', type=int, default=None, help='Shortcut for --set trainer.epochs=...')
    parser.add_argument('--lr', type=float, default=None, help='Shortcut for --set trainer.lr=...')
    parser.add_argument('--lambda-dc', type=float, default=None, help='Shortcut for --set trainer.lambda_dc=...')
    parser.add_argument('--resume', type=str, default=None, help='Resume from a new-format checkpoint (.pt)')
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    overrides = list(args.overrides or [])
    if args.device is not None:
        overrides.append(f'trainer.device={args.device}')
    if args.data_root is not None:
        overrides.append(f'data.root={args.data_root}')
    if args.output_dir is not None:
        overrides.append(f'trainer.output_dir={args.output_dir}')
    if args.epochs is not None:
        overrides.append(f'trainer.epochs={args.epochs}')
    if args.lr is not None:
        overrides.append(f'trainer.lr={args.lr}')
    if args.lambda_dc is not None:
        overrides.append(f'trainer.lambda_dc={args.lambda_dc}')
    if args.resume is not None:
        overrides.append(f'trainer.resume={args.resume}')
    cfg = load_config(args.config, overrides)
    return run_train(cfg)


if __name__ == '__main__':
    raise SystemExit(main())
