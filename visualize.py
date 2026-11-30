import os
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch

from codec import CompressionResult
from constants import ALL_BLOCK_SIZES
from predictors import MODE_SHORT

SIZE_COLORS = {
    4: "#d62728",   # Rød: 4x4 (fineste detaljer + DST-VII)
    8: "#ff7f0e",   # Oransje: 8x8
    16: "#2ca02c",  # Grønn: 16x16 (glattet referanse)
    32: "#1f77b4",  # Blå: 32x32 (glattet referanse)
}
SIZE_CMAP = ListedColormap([SIZE_COLORS[s] for s in ALL_BLOCK_SIZES])

MODE_CMAP = ListedColormap([
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#17becf",
])


def _safe_psnr_values(psnrs: list[float]) -> tuple[list[float], list[str]]:
    finite = [p for p in psnrs if np.isfinite(p)]
    cap = (max(finite) + 4.0) if finite else 60.0
    vals = [p if np.isfinite(p) else cap for p in psnrs]
    labels = [f"{p:.2f} dB" if np.isfinite(p) else "∞ dB" for p in psnrs]
    return vals, labels


def _group_key_and_label(r: CompressionResult) -> tuple[tuple[int, int], str]:
    if not r.is_adaptive_blocks:
        if r.min_block_size == 8:
            return (8, 8), "Fast 8×8\n(Baseline)"
        return (r.min_block_size, r.max_block_size), f"Fast {r.min_block_size}×{r.min_block_size}"
    return (r.min_block_size, r.max_block_size), f"Kvadtre\n{r.min_block_size}–{r.max_block_size}"


def build_comparison_fig(results: list[CompressionResult], baseline: CompressionResult) -> Figure:
    """
    Figur 1: Paret sammenligning (Uten Intra vs. Med Intra) for alle blokkstørrelser
    og adaptivt kvadtre — både Bitrate (BPP) og bildekvalitet (PSNR).
    """
    groups: list[tuple[str, CompressionResult | None, CompressionResult | None]] = []
    seen_order: list[tuple[int, int]] = []
    bucket: dict[tuple[int, int], dict[bool, CompressionResult]] = {}
    label_map: dict[tuple[int, int], str] = {}

    for r in results:
        key, lbl = _group_key_and_label(r)
        if key not in bucket:
            bucket[key] = {}
            seen_order.append(key)
            label_map[key] = lbl
        bucket[key][r.use_prediction] = r

    for key in seen_order:
        groups.append((label_map[key], bucket[key].get(False), bucket[key].get(True)))

    n_grp = len(groups)
    y = np.arange(n_grp, dtype=np.float64)
    bar_h = 0.36

    bpp_no = [g[1].bpp if g[1] is not None else 0.0 for g in groups]
    bpp_in = [g[2].bpp if g[2] is not None else 0.0 for g in groups]
    sav_no = [
        (1.0 - g[1].total_bytes / max(1, baseline.total_bytes)) * 100.0 if g[1] is not None else 0.0
        for g in groups
    ]
    sav_in = [
        (1.0 - g[2].total_bytes / max(1, baseline.total_bytes)) * 100.0 if g[2] is not None else 0.0
        for g in groups
    ]

    raw_psnr = [r.psnr_db for g in groups for r in (g[1], g[2]) if r is not None]
    all_psnr_vals, _ = _safe_psnr_values(raw_psnr)
    psnr_no_vals, psnr_no_lbls = _safe_psnr_values([g[1].psnr_db if g[1] else 0.0 for g in groups])
    psnr_in_vals, psnr_in_lbls = _safe_psnr_values([g[2].psnr_db if g[2] else 0.0 for g in groups])

    fig = Figure(figsize=(11.8, 5.5), dpi=96, constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.11, 1.0], width_ratios=[1.12, 1.0])
    ax_leg = fig.add_subplot(gs[0, :])
    ax_leg.axis("off")
    ax1 = fig.add_subplot(gs[1, 0])
    ax2 = fig.add_subplot(gs[1, 1], sharey=ax1)

    col_no = "#4c72b0"   # Blå: Uten Intra
    col_in = "#1f8a4c"   # Grønn: Med Intra

    b1 = ax1.barh(
        y - bar_h / 2.0, bpp_no, height=bar_h * 0.90,
        color=col_no, edgecolor="#222222", linewidth=0.5,
    )
    b2 = ax1.barh(
        y + bar_h / 2.0, bpp_in, height=bar_h * 0.90,
        color=col_in, edgecolor="#222222", linewidth=0.5,
    )

    max_bpp = max(max(bpp_no), max(bpp_in), 1e-4)
    ax1.set_yticks(y)
    ax1.set_yticklabels([g[0] for g in groups], fontsize=8.4)
    ax1.invert_yaxis()
    ax1.set_xlabel("Bitrate (bpp, lavere er bedre)", fontsize=8.6)
    ax1.set_title(f"Bitrate vs. Baseline 8×8 (Q={baseline.quality})", fontsize=9.4, pad=6)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_xlim(0.0, max_bpp * 1.62)

    for idx, (bar, bpp, sav) in enumerate(zip(b1, bpp_no, sav_no)):
        if groups[idx][1] is None:
            continue
        is_ref = (groups[idx][1] is baseline)
        txt = f"{bpp:.3f} (ref)" if is_ref else f"{bpp:.3f} ({sav:+.1f}%)"
        ax1.text(
            bar.get_width() + max_bpp * 0.02,
            bar.get_y() + bar.get_height() / 2.0,
            txt,
            va="center",
            ha="left",
            fontsize=7.6,
            color="#20385e",
        )

    for idx, (bar, bpp, sav) in enumerate(zip(b2, bpp_in, sav_in)):
        if groups[idx][2] is None:
            continue
        txt = f"{bpp:.3f} ({sav:+.1f}%)"
        ax1.text(
            bar.get_width() + max_bpp * 0.02,
            bar.get_y() + bar.get_height() / 2.0,
            txt,
            va="center",
            ha="left",
            fontsize=7.6,
            fontweight="bold" if idx == n_grp - 1 else "normal",
            color="#11542d",
        )

    p1 = ax2.barh(
        y - bar_h / 2.0, psnr_no_vals, height=bar_h * 0.90,
        color=col_no, edgecolor="#222222", linewidth=0.5,
    )
    p2 = ax2.barh(
        y + bar_h / 2.0, psnr_in_vals, height=bar_h * 0.90,
        color=col_in, edgecolor="#222222", linewidth=0.5,
    )

    p_min = min(all_psnr_vals)
    p_max = max(all_psnr_vals)
    span = max(1.5, p_max - p_min)
    x_lo = max(0.0, p_min - span * 0.45)
    x_hi = p_max + span * 0.72
    ax2.set_xlim(x_lo, x_hi)
    ax2.set_xlabel("PSNR (dB, høyere er bedre)", fontsize=8.6)
    ax2.set_title(f"Bildekvalitet ved Q={baseline.quality}", fontsize=9.4, pad=6)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.tick_params(axis="y", left=False, labelleft=False)

    for idx, (bar, val, lbl) in enumerate(zip(p1, psnr_no_vals, psnr_no_lbls)):
        if groups[idx][1] is None:
            continue
        ax2.text(
            val + (x_hi - x_lo) * 0.02,
            bar.get_y() + bar.get_height() / 2.0,
            lbl,
            va="center",
            ha="left",
            fontsize=7.6,
            color="#20385e",
        )

    for idx, (bar, val, lbl) in enumerate(zip(p2, psnr_in_vals, psnr_in_lbls)):
        if groups[idx][2] is None:
            continue
        ax2.text(
            val + (x_hi - x_lo) * 0.02,
            bar.get_y() + bar.get_height() / 2.0,
            lbl,
            va="center",
            ha="left",
            fontsize=7.6,
            fontweight="bold" if idx == n_grp - 1 else "normal",
            color="#11542d",
        )

    handles = [
        Patch(facecolor=col_no, edgecolor="#222222", linewidth=0.5, label="Uten Intra-prediksjon"),
        Patch(facecolor=col_in, edgecolor="#222222", linewidth=0.5, label="Med Intra-prediksjon (8 moduser + MPM)"),
    ]
    ax_leg.legend(handles=handles, loc="center", ncol=2, frameon=False, fontsize=8.8)
    return fig


def build_rd_curves_fig(rd_data: dict[str, list[CompressionResult]]) -> Figure:
    """Figur 2: Rate-Distortion-kurver (PSNR vs BPP) for ikke-intra og intra-konfigurasjoner."""
    fig = Figure(figsize=(9.6, 5.4), dpi=96, constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.34])
    ax = fig.add_subplot(gs[0, 0])
    ax_leg = fig.add_subplot(gs[0, 1])
    ax_leg.axis("off")

    styles = [
        ("-o", "#4c72b0", 1.9),   # Baseline 8x8 (uten Intra)
        ("--^", "#e07b39", 1.7),  # Fast 16x16 (uten Intra)
        ("-.d", "#8172b3", 1.8),  # Fast 8x8 (+ Intra)
        ("--s", "#3aa06d", 1.9),  # Kvadtre (uten Intra)
        ("-s", "#126332", 2.5),   # Kvadtre (+ Intra)
    ]

    all_finite = [r.psnr_db for lst in rd_data.values() for r in lst if np.isfinite(r.psnr_db)]
    psnr_cap = (max(all_finite) + 4.0) if all_finite else 60.0

    all_bpps = [r.bpp for lst in rd_data.values() for r in lst]
    all_psnrs_plot = [
        r.psnr_db if np.isfinite(r.psnr_db) else psnr_cap
        for lst in rd_data.values()
        for r in lst
    ]

    items = list(rd_data.items())
    for idx, (label, res_list) in enumerate(items):
        bpps = [r.bpp for r in res_list]
        psnrs = [r.psnr_db if np.isfinite(r.psnr_db) else psnr_cap for r in res_list]
        fmt, col, lw = styles[min(idx, len(styles) - 1)]

        ax.plot(bpps, psnrs, fmt, color=col, linewidth=lw, markersize=5.2, label=label)

        if idx == 0:
            for r, p_plot in zip(res_list, psnrs):
                ax.annotate(
                    f"Q{r.quality}",
                    (r.bpp, p_plot),
                    textcoords="offset points",
                    xytext=(5, -12),
                    ha="center",
                    fontsize=7.2,
                    color=col,
                )
        elif idx == len(items) - 1:
            for r, p_plot in zip(res_list, psnrs):
                ax.annotate(
                    f"Q{r.quality}",
                    (r.bpp, p_plot),
                    textcoords="offset points",
                    xytext=(-5, 7),
                    ha="center",
                    fontsize=7.2,
                    fontweight="bold",
                    color=col,
                )

    b_lo, b_hi = min(all_bpps), max(all_bpps)
    p_lo, p_hi = min(all_psnrs_plot), max(all_psnrs_plot)
    b_pad = max(0.06, (b_hi - b_lo) * 0.10)
    p_pad = max(0.8, (p_hi - p_lo) * 0.16)
    ax.set_xlim(max(0.0, b_lo - b_pad), b_hi + b_pad)
    ax.set_ylim(p_lo - p_pad, p_hi + p_pad)

    ax.set_xlabel("Bitrate (bits per piksel)", fontsize=8.8)
    ax.set_ylabel("PSNR (dB)", fontsize=8.8)
    ax.set_title("Rate-Distortion: Uten Intra vs. Med Intra", fontsize=9.8, pad=8)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Plasser tegnforklaring i eget dedikert høyrepanel (aldri over kurver eller Q-merker)
    handles, labels = ax.get_legend_handles_labels()
    ax_leg.legend(handles, labels, loc="center left", frameon=True, framealpha=0.95, fontsize=8.0)
    return fig


def _draw_quadtree_overlay(ax, img_rec: np.ndarray, block_list: list[tuple[int, int, int, int]], h: int, w: int):
    """Tegner hele kvadtre-rutenettet i én batch med LineCollection (~10x raskere enn 1000 Rectangle-patches)."""
    ax.imshow(img_rec)
    segs_by_size: dict[int, list] = {s: [] for s in ALL_BLOCK_SIZES}
    for lr, lc, lsz, _ in block_list:
        if lr >= h or lc >= w:
            continue
        x0 = lc - 0.5
        y0 = lr - 0.5
        x1 = x0 + min(lsz, w - lc)
        y1 = y0 + min(lsz, h - lr)
        segs = segs_by_size[lsz]
        segs.append(((x0, y0), (x1, y0)))
        segs.append(((x1, y0), (x1, y1)))
        segs.append(((x1, y1), (x0, y1)))
        segs.append(((x0, y1), (x0, y0)))

    for s in ALL_BLOCK_SIZES:
        segs = segs_by_size[s]
        if segs:
            lc_obj = LineCollection(
                segs,
                colors=SIZE_COLORS[s],
                linewidths=0.80 if s >= 16 else 0.48,
                alpha=0.90,
            )
            ax.add_collection(lc_obj)

    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(h - 0.5, -0.5)
    ax.axis("off")


def build_visual_quadtree_intra_fig(
    original: np.ndarray,
    baseline: CompressionResult,
    quad_no_pred: CompressionResult,
    quad_intra: CompressionResult,
) -> Figure:
    """
    Figur 3: Direkte visuell sammenligning av Kvadtre UTEN Intra vs. Kvadtre MED Intra:
    - Rad 1: Original | Kvadtre (uten Intra) | Kvadtre (+ Intra)
    - Rad 2: Kvadtre-rutenett (uten Intra) | Kvadtre-rutenett (+ Intra) | Intra-moduskart (Y)
    - Rad 3: Dedikert fargeforklaring uten overlapp.
    """
    fig = Figure(figsize=(12.0, 7.0), dpi=96, constrained_layout=True)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.0, 0.11])
    axes = np.empty((2, 3), dtype=object)
    for r in range(2):
        for c in range(3):
            axes[r, c] = fig.add_subplot(gs[r, c])
    ax_leg = fig.add_subplot(gs[2, :])
    ax_leg.axis("off")

    h, w = original.shape[:2]

    # Rad 1, kol 1: Original
    axes[0, 0].imshow(original)
    axes[0, 0].set_title(f"Original ({w}×{h}, Q={baseline.quality})", fontsize=8.6, pad=4)
    axes[0, 0].axis("off")

    # Rad 1, kol 2: Kvadtre uten Intra
    d_no = (quad_no_pred.total_bytes / max(1, baseline.total_bytes) - 1.0) * 100.0
    p_no = f"{quad_no_pred.psnr_db:.2f} dB" if np.isfinite(quad_no_pred.psnr_db) else "∞ dB"
    axes[0, 1].imshow(quad_no_pred.reconstructed)
    axes[0, 1].set_title(
        f"Kvadtre uten Intra ({d_no:+.1f}% vs 8×8)\n"
        f"{quad_no_pred.total_bytes:,} B | {quad_no_pred.bpp:.3f} bpp | {p_no}",
        fontsize=8.2,
        pad=4,
    )
    axes[0, 1].axis("off")

    # Rad 1, kol 3: Kvadtre med Intra
    d_in = (quad_intra.total_bytes / max(1, baseline.total_bytes) - 1.0) * 100.0
    p_in = f"{quad_intra.psnr_db:.2f} dB" if np.isfinite(quad_intra.psnr_db) else "∞ dB"
    axes[0, 2].imshow(quad_intra.reconstructed)
    axes[0, 2].set_title(
        f"Kvadtre + Intra ({d_in:+.1f}% vs 8×8)\n"
        f"{quad_intra.total_bytes:,} B | {quad_intra.bpp:.3f} bpp | {p_in}",
        fontsize=8.2,
        pad=4,
    )
    axes[0, 2].axis("off")

    # Rad 2, kol 1: Kvadtre-rutenett UTEN Intra
    _draw_quadtree_overlay(axes[1, 0], quad_no_pred.reconstructed, quad_no_pred.y_block_list, h, w)
    pn = quad_no_pred.y_size_area_pct
    axes[1, 0].set_title(
        f"Rutenett uten Intra ({len(quad_no_pred.y_block_list)} Y-bl.)\n"
        f"4:{pn[4]:.0f}%  8:{pn[8]:.0f}%  16:{pn[16]:.0f}%  32:{pn[32]:.0f}%",
        fontsize=8.0,
        pad=4,
    )

    # Rad 2, kol 2: Kvadtre-rutenett MED Intra
    _draw_quadtree_overlay(axes[1, 1], quad_intra.reconstructed, quad_intra.y_block_list, h, w)
    pi = quad_intra.y_size_area_pct
    axes[1, 1].set_title(
        f"Rutenett med Intra ({len(quad_intra.y_block_list)} Y-bl.)\n"
        f"4:{pi[4]:.0f}%  8:{pi[8]:.0f}%  16:{pi[16]:.0f}%  32:{pi[32]:.0f}%",
        fontsize=8.0,
        pad=4,
    )

    # Rad 2, kol 3: Intra-moduskart (Y)
    im_m = axes[1, 2].imshow(quad_intra.y_mode_map, cmap=MODE_CMAP, vmin=-0.5, vmax=7.5, interpolation="nearest")
    axes[1, 2].set_title("Intra-moduskart (Kvadtre + Intra)", fontsize=8.2, pad=4)
    axes[1, 2].axis("off")
    cbar_m = fig.colorbar(im_m, ax=axes[1, 2], ticks=range(8), fraction=0.055, pad=0.03, shrink=0.86)
    cbar_m.ax.set_yticklabels(
        [f"{MODE_SHORT[i]} {quad_intra.y_mode_area_pct[i]:.0f}%" for i in range(8)],
        fontsize=7.0,
    )

    size_handles = [
        Patch(facecolor="none", edgecolor=SIZE_COLORS[s], linewidth=1.6, label=f"Blokk {s}×{s}")
        for s in ALL_BLOCK_SIZES
    ]
    ax_leg.legend(handles=size_handles, loc="center", ncol=4, frameon=False, fontsize=8.2)
    return fig


def build_prediction_and_size_breakdown_fig(
    baseline: CompressionResult,
    quad_intra: CompressionResult,
    quad_no_pred: CompressionResult,
) -> Figure:
    """
    Figur 4: Predikert Y-flate, Intra-residual |Y - pred| og prediksjonsmodus per blokkstørrelse.
    Dedikert bunnrad til fargeforklaring slik at ingenting klippes eller overlapper.
    """
    fig = Figure(figsize=(12.0, 5.4), dpi=96, constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.12], width_ratios=[1.0, 1.08, 1.05])
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])
    ax_leg = fig.add_subplot(gs[1, :])
    ax_leg.axis("off")

    # Panel 1: Predikert Y-flate
    ax0.imshow(quad_intra.y_prediction_map, cmap="gray", vmin=0.0, vmax=255.0)
    mae = float(np.mean(np.abs(quad_intra.y_residual_map)))
    ax0.set_title(f"Predikert Y-flate (Kvadtre + Intra)\nResidual MAE = {mae:.2f}", fontsize=8.6, pad=5)
    ax0.axis("off")

    # Panel 2: Intra-residual vs ikke-intra energi
    vmax = max(5.0, float(np.percentile(np.abs(baseline.y_residual_map), 98)))
    im_r = ax1.imshow(np.abs(quad_intra.y_residual_map), cmap="magma", vmin=0.0, vmax=vmax)
    if baseline.y_residual_energy > 1e-9:
        e_drop = (1.0 - quad_intra.y_residual_energy / baseline.y_residual_energy) * 100.0
        drop_txt = f" (-{e_drop:.1f}%)"
    else:
        drop_txt = ""
    ax1.set_title(
        f"Intra-residual |Y − pred|\nMSE: {quad_intra.y_residual_energy:.1f}{drop_txt} vs {quad_no_pred.y_residual_energy:.0f}",
        fontsize=8.4,
        pad=5,
    )
    ax1.axis("off")
    cbar_r = fig.colorbar(im_r, ax=ax1, fraction=0.052, pad=0.03, shrink=0.78)
    cbar_r.ax.tick_params(labelsize=7.3)

    # Panel 3: Modusfordeling per blokkstørrelse
    p_i = quad_intra.y_size_area_pct
    present_sizes = [s for s in ALL_BLOCK_SIZES if p_i[s] > 0.05]
    if not present_sizes:
        present_sizes = [8]

    x = np.arange(len(present_sizes))
    bottom = np.zeros(len(present_sizes))
    mode_colors = MODE_CMAP.colors

    counts_sm = np.zeros((len(present_sizes), 8), dtype=np.float64)
    size_to_col = {s: idx for idx, s in enumerate(present_sizes)}
    for _, _, lsz, lmode in quad_intra.y_block_list:
        if lsz in size_to_col and 0 <= lmode < 8:
            counts_sm[size_to_col[lsz], lmode] += lsz * lsz

    row_sums = np.maximum(1.0, counts_sm.sum(axis=1, keepdims=True))
    pct_sm = 100.0 * counts_sm / row_sums

    for m in range(8):
        vals = pct_sm[:, m]
        ax2.bar(
            x, vals, bottom=bottom, width=0.52,
            color=mode_colors[m], edgecolor="white", linewidth=0.35,
        )
        for j, v in enumerate(vals):
            if v >= 12.0:
                ax2.text(
                    x[j], bottom[j] + v / 2.0, f"{v:.0f}%",
                    ha="center", va="center", color="white", fontsize=7.2, fontweight="bold",
                )
        bottom += vals

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{s}×{s}\n({p_i[s]:.0f}%)" for s in present_sizes], fontsize=7.9)
    ax2.set_ylabel("Andel av areal (%)", fontsize=8.3)
    ax2.set_title("Modusvalg per blokkstørrelse", fontsize=8.6, pad=5)
    ax2.set_ylim(0, 104)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.tick_params(axis="y", labelsize=7.6)

    mode_handles = [
        Patch(facecolor=mode_colors[m], edgecolor="none", label=MODE_SHORT[m])
        for m in range(8)
    ]
    ax_leg.legend(handles=mode_handles, loc="center", ncol=8, frameon=False, fontsize=8.0)
    return fig


def save_all_figures(figs: dict[str, Figure], out_dir: str) -> list[str]:
    """Lagre alle figurer som PNG-filer i valgt mappe."""
    saved = []
    for filename, fig in figs.items():
        path = os.path.join(out_dir, filename)
        fig.savefig(path, dpi=150)
        saved.append(path)
    return saved
