"""Check data consistency and run one frame through the CHM-VN model.

Example:
    python check_streaming_chm.py --device cuda
    python check_streaming_chm.py --file data/<volume>.h5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
_SRC = _ROOT / 'src'
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from streaming_chm.check import run_check  # noqa: E402
from streaming_chm.config import DEFAULT_CONFIG, load_config  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Data and single-frame model sanity check')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG, help='YAML config path')
    parser.add_argument('--set', dest='overrides', action='append', default=[], metavar='KEY=VALUE',
                        help='Override any config field, e.g. --set model.use_chm=false')
    parser.add_argument('--device', type=str, default=None, help='Shortcut for --set trainer.device=...')
    parser.add_argument('--data-root', type=str, default=None, help='Shortcut for --set data.root=...')
    parser.add_argument('--file', type=str, default=None, help='Specific .h5 file (default: first under data.root)')
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    overrides = list(args.overrides or [])
    if args.device is not None:
        overrides.append(f'trainer.device={args.device}')
    if args.data_root is not None:
        overrides.append(f'data.root={args.data_root}')
    cfg = load_config(args.config, overrides)
    return run_check(cfg, file=args.file)


if __name__ == '__main__':
    raise SystemExit(main())
