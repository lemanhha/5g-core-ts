#!/usr/bin/env python3
"""
Generate the V5G-Core-TS architecture figure for the paper.

A compact, symbol-first schematic of the router pipeline implemented in
benchmark_5gc_forecasting.py: per-series inner train/validation split ->
candidate library (signed statistical + ridge + optional event-aware
ridge) -> validation-MAE selection (argmin) -> refit on the full window
-> rolling-origin forecast. This is the architecture only -- no baseline
/ comparison branch is drawn, since those are not part of the method.

Output: results/figures/fig_architecture.png (or --out-path), sized for an
IEEE two-column \\figure* (full text width, ~7.1in on the printed page).
"""

import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Circle

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 15,
})

FIG_W, FIG_H = 15.0, 3.35

C_INPUT = "#E8EEF7"
C_FIT = "#CFE8D6"
C_VAL = "#FBD9A5"
C_CHIP = "#FFF3D6"
C_CHIP_EVT = "#FDECD9"
C_WIN = "#F4B93E"
C_REFIT = "#DCEEE3"
C_OUTPUT = "#E8EEF7"
EDGE = "#4A4A4A"
ARROW = "#333333"
TEXT = "#1A1A1A"


def box(ax, xy, w, h, text, facecolor, fontsize=13, weight="normal",
        edgecolor=EDGE, lw=1.4, rounding=0.10, linestyle="solid", zorder=3):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={rounding}",
        linewidth=lw, edgecolor=edgecolor, facecolor=facecolor,
        linestyle=linestyle, zorder=zorder,
    )
    ax.add_patch(patch)
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                 fontsize=fontsize, fontweight=weight, color=TEXT,
                 zorder=zorder + 1, linespacing=1.3)
    return patch


def chip(ax, cx, cy, w, h, text, facecolor, fontsize=10.5, lw=1.1,
         linestyle="solid", highlight=False):
    x, y = cx - w / 2, cy - h / 2
    edge = "#B8860B" if highlight else EDGE
    lw2 = 2.2 if highlight else lw
    box(ax, (x, y), w, h, text, facecolor, fontsize=fontsize,
        edgecolor=edge, lw=lw2, rounding=0.5 * h, linestyle=linestyle)


def arrow(ax, p0, p1, color=ARROW, lw=2.0, mutation=16,
          connectionstyle="arc3,rad=0.0", ls="solid"):
    a = FancyArrowPatch(
        p0, p1, arrowstyle="-|>", mutation_scale=mutation,
        linewidth=lw, color=color, connectionstyle=connectionstyle,
        zorder=2, linestyle=ls,
    )
    ax.add_patch(a)


def sparkline(ax, cx, cy, w, h, kind="hist", color="#2C6FA0"):
    """Small inline waveform icon drawn with plain ax.plot (no inset axes)."""
    n = 40
    t = np.linspace(0, 1, n)
    rng = np.random.default_rng(3 if kind == "hist" else 7)
    y = np.sin(2 * np.pi * 2.2 * t) * 0.35 + rng.normal(0, 0.10, n)
    y = y - y.mean()
    xs = cx - w / 2 + t * w
    ys = cy + y * h
    if kind == "forecast":
        split = int(n * 0.62)
        ax.plot(xs[:split + 1], ys[:split + 1], color=color, lw=1.8, zorder=4)
        ax.plot(xs[split:], ys[split:], color="#C24B2C", lw=1.8,
                 linestyle=(0, (3, 2)), zorder=4)
        ax.axvline(xs[split], color="#999999", lw=0.9, linestyle=(0, (2, 2)), ymin=0.05, ymax=0.95)
    else:
        ax.plot(xs, ys, color=color, lw=1.8, zorder=4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-path", default="results/figures/fig_architecture.png")
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 3.35)
    ax.axis("off")

    ax.text(7.5, 3.12, "V5G-Core-TS Router (per series $s$)",
            ha="center", va="center", fontsize=18, fontweight="bold", color=TEXT)

    y0, h0 = 0.55, 1.55
    GAP = 0.34

    # ------------------------------------------------------------------
    # 1. Input series
    # ------------------------------------------------------------------
    in_x, in_w = 0.25, 1.55
    box(ax, (in_x, y0), in_w, h0, "", C_INPUT)
    sparkline(ax, in_x + in_w / 2, y0 + h0 * 0.62, in_w * 0.72, 0.32)
    ax.text(in_x + in_w / 2, y0 + 0.28, "$y^{(s)}_{1:t_{\\mathrm{tr}}}$",
            ha="center", va="center", fontsize=13)

    # ------------------------------------------------------------------
    # 2. Inner split timeline
    # ------------------------------------------------------------------
    sp_x, sp_w = in_x + in_w + GAP, 1.9
    box(ax, (sp_x, y0), sp_w, h0, "", "#FFFFFF", lw=1.3)
    bar_x0, bar_x1 = sp_x + 0.15, sp_x + sp_w - 0.15
    bar_y, bar_h = y0 + 0.72, 0.42
    split_frac = 0.62
    split_x = bar_x0 + split_frac * (bar_x1 - bar_x0)
    box(ax, (bar_x0, bar_y), split_x - bar_x0, bar_h, "fit", C_FIT, fontsize=10, rounding=0.06)
    box(ax, (split_x, bar_y), bar_x1 - split_x, bar_h, "val", C_VAL, fontsize=10, rounding=0.06)
    for xt in np.linspace(split_x, bar_x1, 4)[1:]:
        ax.plot([xt, xt], [bar_y - 0.05, bar_y + bar_h + 0.05], color="#8A5A00", lw=0.9)
    ax.text(sp_x + sp_w / 2, y0 + 1.28, "Inner split", ha="center", va="center",
            fontsize=12.5, fontweight="bold")
    ax.text(sp_x + sp_w / 2, y0 + 0.24, "stride $H$", ha="center", va="center", fontsize=10.5, color="#555555")
    arrow(ax, (in_x + in_w, y0 + h0 / 2), (sp_x, y0 + h0 / 2))

    # ------------------------------------------------------------------
    # 3. Candidate library chips
    # ------------------------------------------------------------------
    cd_x, cd_w = sp_x + sp_w + GAP, 4.55
    box(ax, (cd_x, y0), cd_w, h0, "", "#FFFDF6", lw=1.3)
    ax.text(cd_x + cd_w / 2, y0 + h0 + 0.16, "Candidate library $\\mathcal{M}$",
            ha="center", va="center", fontsize=13, fontweight="bold")

    labels = ["Last", "Zero", "Mean", "Median", "Seasonal", "Seas-Mean", "Ridge$_\\alpha$"]
    cols, rows = 4, 2
    pad_x, pad_y = 0.28, 0.30
    inner_w = cd_w - 2 * pad_x
    inner_h = h0 - 2 * pad_y
    cw, ch = inner_w / cols - 0.10, inner_h / rows - 0.10
    positions = []
    for i, lab in enumerate(labels):
        r, c = divmod(i, cols)
        cx = cd_x + pad_x + cw / 2 + c * (inner_w / cols)
        cy = y0 + h0 - pad_y - ch / 2 - r * (inner_h / rows)
        positions.append((cx, cy))
        chip(ax, cx, cy, cw, ch, lab, C_CHIP, fontsize=10.3)

    # event-aware chip (dashed, conditional), placed as the 8th slot
    r, c = divmod(7, cols)
    evt_cx = cd_x + pad_x + cw / 2 + c * (inner_w / cols)
    evt_cy = y0 + h0 - pad_y - ch / 2 - r * (inner_h / rows)
    chip(ax, evt_cx, evt_cy, cw, ch, "Event-aware\n(if $x^{(s)}$)", C_CHIP_EVT, fontsize=8.8, linestyle="dashed")
    positions.append((evt_cx, evt_cy))

    arrow(ax, (sp_x + sp_w, y0 + h0 / 2), (cd_x, y0 + h0 / 2))

    # highlight the winning chip (illustrative: a ridge-family candidate)
    win_cx, win_cy = positions[6]
    chip(ax, win_cx, win_cy, cw, ch, "Ridge$_\\alpha$", C_WIN, fontsize=10.3, highlight=True)

    # ------------------------------------------------------------------
    # 4. argmin funnel -> selected model
    # ------------------------------------------------------------------
    fn_x0 = cd_x + cd_w + 0.10
    fn_x1 = fn_x0 + 0.85
    fn_top, fn_bot = y0 + h0 - 0.10, y0 + h0 / 2 - 0.30
    funnel = Polygon(
        [(fn_x0, y0 + h0), (fn_x0, y0), (fn_x1, y0 + h0 / 2 - 0.32), (fn_x1, y0 + h0 / 2 + 0.32)],
        closed=True, facecolor="#EAE1F5", edgecolor=EDGE, linewidth=1.3, zorder=3,
    )
    ax.add_patch(funnel)
    ax.text((fn_x0 + fn_x1) / 2, y0 + h0 + 0.16, "$\\arg\\min_j \\mathrm{ValMAE}$",
            ha="center", va="center", fontsize=11.5, fontweight="bold")
    arrow(ax, (win_cx + cw / 2 + 0.02, win_cy), (fn_x0 + 0.05, y0 + h0 / 2), lw=1.3, mutation=12)

    # ------------------------------------------------------------------
    # 5. Refit
    # ------------------------------------------------------------------
    rf_x, rf_w = fn_x1 + GAP, 1.55
    box(ax, (rf_x, y0), rf_w, h0, "Refit\n$m_{j^\\star}$ on\n$y_{1:t_{\\mathrm{tr}}}$", C_REFIT, fontsize=12)
    arrow(ax, (fn_x1, y0 + h0 / 2), (rf_x, y0 + h0 / 2))

    # ------------------------------------------------------------------
    # 6. Output forecast
    # ------------------------------------------------------------------
    out_x = rf_x + rf_w + GAP
    out_w = 15.0 - out_x - 0.25
    box(ax, (out_x, y0), out_w, h0, "", C_OUTPUT)
    sparkline(ax, out_x + out_w / 2, y0 + h0 * 0.62, out_w * 0.75, 0.32, kind="forecast")
    ax.text(out_x + out_w / 2, y0 + 0.28, "$\\hat{y}^{(s)}_{o+1:o+H}$",
            ha="center", va="center", fontsize=13)
    arrow(ax, (rf_x + rf_w, y0 + h0 / 2), (out_x, y0 + h0 / 2))

    # ax.text(7.5, 0.14,
    #         "Repeated independently for every $s \\in \\mathcal{S}$ — no test-set feedback.",
    #         ha="center", va="center", fontsize=12, style="italic", color="#444444")

    plt.tight_layout()
    fig.savefig(args.out_path, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"Saved {args.out_path}")


if __name__ == "__main__":
    main()