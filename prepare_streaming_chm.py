"""Prepare dataset: validate H5 volumes, create/verify 8:1:1 split manifest and check model inputs.

Example:
    python prepare_streaming_chm.py --config configs/streaming_chm.yaml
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
from streaming_chm.prepare import run_prepare  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Validate data, create 8:1:1 split manifest and check model inputs',
    )
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG, help='YAML config path')
    parser.add_argument('--set', dest='overrides', action='append', default=[], metavar='KEY=VALUE',
                        help='Override any config field, e.g. --set data.root=data')
    parser.add_argument('--data-root', type=str, default=None, help='Shortcut for --set data.root=...')
    parser.add_argument('--manifest', type=str, default=None, help='Override data.split_manifest path')
    parser.add_argument('--force', action='store_true', help='Regenerate an existing split manifest')
    parser.add_argument('--no-input-check', action='store_true', help='Skip the per-split model-input sample check')
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    overrides = list(args.overrides or [])
    if args.data_root is not None:
        overrides.append(f'data.root={args.data_root}')
    cfg = load_config(args.config, overrides)
    return run_prepare(cfg, manifest=args.manifest, force=args.force, no_input_check=args.no_input_check)


if __name__ == '__main__':
    raise SystemExit(main())
