import os

# Hindre OpenBLAS/MKL tråd-synkronisering på små matriser (gir 3–5x høyere fart)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import time
import numpy as np

from codec import compress_image
from constants import ALL_BLOCK_SIZES
from predictors import warmup_predictor_cache
from test_images import load_image
from visualize import (
    build_comparison_fig,
    build_prediction_and_size_breakdown_fig,
    build_rd_curves_fig,
    build_visual_quadtree_intra_fig,
    save_all_figures,
)


def print_summary_table(results, baseline) -> None:
    header = (
        f"{'Konfigurasjon':<28} | {'Intra':>5} | {'Bytes':>7} | {'BPP':>6} | {'Endring':>8} | "
        f"{'PSNR':>7} | {'ResMSE':>8} | {'Y-bl.':>5} | {'Fordeling (4/8/16/32)':<21} | {'OK'}"
    )
    print("\n" + header)
    print("-" * len(header))
    for r in results:
        sav = (1.0 - r.total_bytes / max(1, baseline.total_bytes)) * 100.0
        sav_str = "ref" if r is baseline else f"{sav:+.2f}%"
        psnr_str = f"{r.psnr_db:>7.2f}" if np.isfinite(r.psnr_db) else f"{'inf':>7}"
        p = r.y_size_area_pct
        dist = f"{p[4]:3.0f}%/{p[8]:3.0f}%/{p[16]:3.0f}%/{p[32]:3.0f}%"
        ok_str = "OK" if r.roundtrip_verified else "FEIL"
        print(
            f"{r.name:<28} | {'Ja' if r.use_prediction else 'Nei':>5} | {r.total_bytes:>7,} | "
            f"{r.bpp:>6.3f} | {sav_str:>8} | {psnr_str} | {r.y_residual_energy:>8.1f} | "
            f"{len(r.y_block_list):>5,} | {dist:<21} | {ok_str}"
        )


def run_cli(
    image_path: str | None,
    quality: int,
    min_block_size: int = 4,
    max_block_size: int = 32,
    max_size: int = 384,
) -> None:
    warmup_predictor_cache()
    out_dir = os.path.dirname(os.path.abspath(__file__))
    img = load_image(image_path, max_size=max_size)
    label = os.path.basename(image_path) if image_path else "syntetisk testbilde"
    print(
        f"Kjører rask sammenligning uten/med Intra på {label} ({img.shape[1]}x{img.shape[0]}) "
        f"ved Q={quality}, kvadtre={min_block_size}x{min_block_size}..{max_block_size}x{max_block_size} ..."
    )

    t0 = time.perf_counter()

    all_results = [
        compress_image(img, quality, 4, 4, use_prediction=False),
        compress_image(img, quality, 4, 4, use_prediction=True),
        compress_image(img, quality, 8, 8, use_prediction=False),
        compress_image(img, quality, 8, 8, use_prediction=True),
        compress_image(img, quality, 16, 16, use_prediction=False),
        compress_image(img, quality, 16, 16, use_prediction=True),
        compress_image(img, quality, 32, 32, use_prediction=False),
        compress_image(img, quality, 32, 32, use_prediction=True),
    ]
    baseline_8 = all_results[2]

    if min_block_size < max_block_size:
        quad_no_pred = compress_image(img, quality, min_block_size, max_block_size, use_prediction=False)
        quad_intra = compress_image(img, quality, min_block_size, max_block_size, use_prediction=True)
        all_results.extend([quad_no_pred, quad_intra])
    else:
        idx_pair = ALL_BLOCK_SIZES.index(min_block_size) * 2
        quad_no_pred = all_results[idx_pair]
        quad_intra = all_results[idx_pair + 1]

    t_10 = time.perf_counter() - t0
    print_summary_table(all_results, baseline_8)
    print(f"\nTid for alle {len(all_results)} konfigurasjoner (100 % verifisert): {t_10:.2f} s")

    qualities = [15, 30, 50, 75, 90]
    reuse = {(r.quality, r.min_block_size, r.max_block_size, r.use_prediction): r for r in all_results}

    def _rd(q, mn, mx, up):
        return reuse.get((q, mn, mx, up)) or compress_image(img, q, mn, mx, up, verify_roundtrip=False, need_maps=False)

    rd_data = {
        "Baseline 8×8 (uten Intra)": [_rd(q, 8, 8, False) for q in qualities],
        "Fast 16×16 (uten Intra)": [_rd(q, 16, 16, False) for q in qualities],
        "Fast 8×8 (+ Intra)": [_rd(q, 8, 8, True) for q in qualities],
        quad_no_pred.name: [_rd(q, min_block_size, max_block_size, False) for q in qualities],
        quad_intra.name: [_rd(q, min_block_size, max_block_size, True) for q in qualities],
    }

    figs = {
        "fig1_comparison.png": build_comparison_fig(all_results, baseline_8),
        "fig2_rd_curve.png": build_rd_curves_fig(rd_data),
        "fig3_visual_quadtree_intra.png": build_visual_quadtree_intra_fig(img, baseline_8, quad_no_pred, quad_intra),
        "fig4_prediction_and_scales.png": build_prediction_and_size_breakdown_fig(baseline_8, quad_intra, quad_no_pred),
    }
    saved = save_all_figures(figs, out_dir)

    elapsed = time.perf_counter() - t0
    print(f"Ferdig inkl. RD-kurve og 4 PNG-figurer på {elapsed:.2f} s:")
    for f in saved:
        print(f"  - {os.path.basename(f)}")


def main():
    parser = argparse.ArgumentParser(
        description="Rask Kvadtre-JPEG (4x4..32x32) sammenligning uten og med skalatilpasset intra-prediksjon."
    )
    parser.add_argument("file", nargs="?", default=None, help="Valgfri bildefil direkte som posisjonelt argument.")
    parser.add_argument("--image", type=str, default=None, help="Sti til eget bilde (valgfritt).")
    parser.add_argument("--quality", type=int, default=50, help="JPEG-kvalitet 1..100 (standard: 50).")
    parser.add_argument(
        "--min-block",
        type=int,
        choices=ALL_BLOCK_SIZES,
        default=4,
        help="Minste blokkstørrelse i kvadtre: 4, 8, 16 eller 32 (standard: 4).",
    )
    parser.add_argument(
        "--max-block",
        type=int,
        choices=ALL_BLOCK_SIZES,
        default=32,
        help="Største blokkstørrelse i kvadtre: 4, 8, 16 eller 32 (standard: 32).",
    )
    parser.add_argument("--max-size", type=int, default=384, help="Maks bredde/høyde i piksler (standard: 384).")
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Kjør uten GUI og lagre kun PNG-figurer + terminaltabell.",
    )
    args = parser.parse_args()
    img_arg = args.image or args.file
    mn, mx = min(args.min_block, args.max_block), max(args.min_block, args.max_block)

    if args.no_gui:
        run_cli(img_arg, args.quality, min_block_size=mn, max_block_size=mx, max_size=args.max_size)
    else:
        from gui import launch_gui

        launch_gui(image_path=img_arg, quality=args.quality, min_block_size=mn, max_block_size=mx)


if __name__ == "__main__":
    main()
