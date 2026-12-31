"""Run CHM-VN streaming inference and save predicted magnitudes + metrics.

Example:
    python infer_streaming_chm.py --checkpoint runs/streaming_chm/checkpoints/best_psnr.pt --split test --device cuda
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
from streaming_chm.evaluation import run_evaluate  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Run streaming inference and save predicted magnitudes + metrics')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG, help='YAML config path')
    parser.add_argument('--set', dest='overrides', action='append', default=[], metavar='KEY=VALUE',
                        help='Override any config field, e.g. --set data.max_frames=null')
    parser.add_argument('--device', type=str, default=None, help='Shortcut for --set trainer.device=...')
    parser.add_argument('--data-root', type=str, default=None, help='Shortcut for --set data.root=...')
    parser.add_argument('--checkpoint', type=str, required=True, help='Trained checkpoint .pt')
    parser.add_argument('--files', nargs='*', default=None, help='Explicit inference volumes')
    parser.add_argument('--split', choices=['train', 'val', 'test'], default='test',
                        help='Split when --files is not given')
    parser.add_argument('--max-volumes', type=int, default=None, help='Limit number of inference volumes')
    parser.add_argument('--save-preds', type=str, default='runs/streaming_chm/infer_preds',
                        help='Directory to save predicted magnitudes (.pt per volume)')
    parser.add_argument('--visualization-dir', type=str, default=None,
                        help='PNG overview directory, defaults to --save-preds')
    parser.add_argument('--no-visualizations', action='store_true',
                        help='Skip four-row PNG overviews')
    parser.add_argument('--history-mode', choices=['normal', 'bypass_chm', 'wrong_history'], default='normal',
                        help='History diagnostic mode: normal / bypass_chm / wrong_history (offline)')
    parser.add_argument('--output', type=str, default='runs/streaming_chm/infer_metrics.json',
                        help='Write JSON summary to this path')
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    overrides = list(args.overrides or [])
    if args.device is not None:
        overrides.append(f'trainer.device={args.device}')
    if args.data_root is not None:
        overrides.append(f'data.root={args.data_root}')
    cfg = load_config(args.config, overrides)
    return run_evaluate(
        cfg,
        checkpoint=args.checkpoint,
        files=args.files,
        split=args.split,
        max_volumes=args.max_volumes,
        save_preds=args.save_preds,
        output=args.output,
        overrides=overrides,
        history_mode=args.history_mode,
        save_visualizations=not args.no_visualizations,
        visualization_dir=args.visualization_dir,
    )


if __name__ == '__main__':
    raise SystemExit(main())
