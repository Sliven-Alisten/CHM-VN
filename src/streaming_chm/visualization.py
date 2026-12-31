"""Save frame-wise MRI reconstruction comparisons as PNG figures."""

from pathlib import Path
from textwrap import fill

import torch


def save_reconstruction_overview(
        target: torch.Tensor,
        zero_filled: torch.Tensor,
        reconstruction: torch.Tensor,
        zero_metrics: dict,
        recon_metrics: dict,
        title: str,
        path: Path,
        cascades: int,
        frames_per_page: int = 20,
) -> list[Path]:
    """Save [1,T,H,W] images in four rows, with one column per frame.

    Images share the ground-truth maximum of each frame as their display scale.
    The error is absolute magnitude error divided by that same maximum.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    if target.ndim != 4 or target.shape[0] != 1 or target.shape != zero_filled.shape or target.shape != reconstruction.shape:
        raise ValueError('Expected matching [1,T,H,W] image tensors')
    if frames_per_page < 1 or target.shape[1] < 1:
        raise ValueError('Expected at least one frame per page and one frame')
    gt = target.detach().float().cpu()[0]
    zf = zero_filled.detach().abs().float().cpu()[0]
    recon = reconstruction.detach().abs().float().cpu()[0]
    scale = gt.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
    gt, zf, recon = gt / scale, zf / scale, recon / scale
    error = (recon - gt).abs()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    total = gt.shape[0]
    outputs = []
    for start in range(0, total, frames_per_page):
        end = min(start + frames_per_page, total)
        count = end - start
        fig = Figure(figsize=(max(9.0, count * 2.05 + 1.8), 12.0), dpi=140, facecolor='white')
        FigureCanvasAgg(fig)
        grid = fig.add_gridspec(4, count, left=0.105, right=0.935, bottom=0.045,
                                top=0.84 if count <= 4 else 0.89,
                                wspace=0.14, hspace=0.18)
        axes = [[fig.add_subplot(grid[row, col]) for col in range(count)] for row in range(4)]
        images = (gt, zf, recon, error)
        error_artist = None
        for col, frame in enumerate(range(start, end)):
            for row in range(4):
                ax = axes[row][col]
                if row == 3:
                    error_artist = ax.imshow(images[row][frame].numpy(), cmap='magma', vmin=0, vmax=0.25)
                else:
                    ax.imshow(images[row][frame].numpy(), cmap='gray', vmin=0, vmax=1)
                ax.set_axis_off()
            axes[0][col].set_title(f'Frame {frame + 1}', fontsize=11, pad=8)

        def metric_label(name, metrics):
            psnr = float(metrics['psnr'].detach().float().mean().cpu())
            ssim = float(metrics['ssim'].detach().float().mean().cpu())
            return f'{name}\nPSNR {psnr:.2f} dB | SSIM {ssim:.4f}'

        labels = ('Ground truth', metric_label('Zero-filled', zero_metrics),
                  metric_label(f'Reconstruction ({cascades} cascades)', recon_metrics), '|Recon - GT| / GT max')
        for row, label in enumerate(labels):
            box = grid[row, 0].get_position(fig)
            fig.text(0.043, (box.y0 + box.y1) / 2, label, rotation=90,
                     ha='center', va='center', fontsize=11)
        box = grid[3, count - 1].get_position(fig)
        cax = fig.add_axes([0.952, box.y0 + box.height * 0.08, 0.009, box.height * 0.84])
        fig.colorbar(error_artist, cax=cax, label='Relative error (vmax=0.25)')
        suffix = f' | frames {start + 1}–{end}' if total > frames_per_page else ''
        heading = fill(title + suffix, width=65) if count <= 4 else title + suffix
        fig.suptitle(heading, fontsize=12 if count <= 4 else 16, y=0.97)
        out = path if total <= frames_per_page else path.with_name(f'{path.stem}_part{start // frames_per_page + 1:02d}{path.suffix}')
        fig.savefig(out, dpi=140, facecolor='white')
        fig.clear()
        outputs.append(out)
    return outputs
