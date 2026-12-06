#!/usr/bin/env python3
"""Render the four paper figures from external analysis inputs."""
from __future__ import annotations

import csv
import gzip
import json
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7.5,
    "axes.titlesize": 8.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.4,
    "xtick.labelsize": 6.7,
    "ytick.labelsize": 6.7,
    "legend.fontsize": 6.2,
    "axes.linewidth": 0.62,
    "xtick.major.width": 0.58,
    "ytick.major.width": 0.58,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "xtick.major.pad": 1.8,
    "ytick.major.pad": 1.8,
    "axes.labelpad": 1.9,
    "axes.titlepad": 4.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_RAW = "#B8372B"
C_TSN = "#D98A0B"
C_TSB = "#0E7C6B"
C_TSB_DARK = "#08584C"
C_ERR = "#2E5C9A"
C_RBR = "#6E529C"
C_SURV = "#64707D"
C_INK = "#1E293B"
C_MUTE = "#55606E"
C_LINE = "#C3CBD5"
C_GRID = "#ECEFF3"
C_ZERO = "#94A0AD"
BG_GOOD = "#E6F4F0"
MINUS = "−"

TASK_NAME = {
    "cars": "Cars", "cifar100": "CIFAR-100", "dermamnist": "DermaMNIST",
    "dtd": "DTD", "eurosat": "EuroSAT", "gtsrb": "GTSRB", "pets": "Pets",
    "resisc45": "RESISC45", "stl10": "STL-10", "sun397": "SUN397",
}

FULL = 6.75


def load_json(path: Path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as f:
            return json.load(f)
    return json.loads(path.read_text())


def style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#5B6570")
    ax.tick_params(colors=C_INK)
    if grid:
        ax.grid(axis=grid, color=C_GRID, linewidth=0.55, zorder=0)
    ax.set_axisbelow(True)


def minus_fmt(x: float, fmt: str = "{:g}") -> str:
    return fmt.format(x).replace("-", MINUS)


def set_minus_ticks(ax, axis="y", fmt="{:g}"):
    ticks = ax.get_yticks() if axis == "y" else ax.get_xticks()
    labels = [minus_fmt(t, fmt) for t in ticks]
    if axis == "y":
        ax.set_yticklabels(labels)
    else:
        ax.set_xticklabels(labels)


def break_marks(ax_top, ax_bot):
    kw = dict(marker=[(-1, -0.5), (1, 0.5)], markersize=4.6, linestyle="none",
              color="#5B6570", mec="#5B6570", mew=0.65, clip_on=False)
    ax_top.plot([0], [0], transform=ax_top.transAxes, **kw)
    ax_bot.plot([0], [1], transform=ax_bot.transAxes, **kw)


def save(fig, stem: str, pad: float = 0.025):
    """Crop the white space above and below the drawn content; keep the full width so
    the figure is placed at \\textwidth without rescaling its fonts."""
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    box = Bbox([[0.0, max(0.0, bb.y0 - pad)], [fig.get_figwidth(), min(fig.get_figheight(), bb.y1 + pad)]])
    fig.savefig(FIGS / f"{stem}.pdf", bbox_inches=box)
    fig.savefig(FIGS / f"{stem}.png", dpi=300, bbox_inches=box)
    plt.close(fig)
    print(f"Saved {FIGS / stem}.pdf and .png ({72 * box.height:.1f} pt tall)")


def load_real_searches():
    vision_searches = load_json(EXP_DIR / "vision_searches.json")
    language_searches = load_json(EXP_DIR / "language_searches.json")

    v_blocks = defaultdict(dict)
    for h in vision_searches["histories"]:
        c = h["cell"]
        v_blocks[(c["dataset"], c["backbone"], c["proposer"], c["seed"])][c["monitor"]] = h

    l_blocks = defaultdict(dict)
    for r in language_searches["results"]:
        l_blocks[(r["task"], r["model"], r["seed"])][r["monitor"]] = r

    return vision_searches, language_searches, v_blocks, l_blocks


def cluster_mean_se(cluster_dict: dict):
    vals = np.array([np.mean(v) for v in cluster_dict.values()])
    se = float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
    return float(vals.mean()), se


# ===========================================================================
# SHARED PANEL (a) FOR FIGURE 1: DTD Replay with All 35 States Visible
# ===========================================================================
def draw_fig1_panel_a(fig, left=0.062, bot=0.205, width=0.365, top=0.845):
    pdata = load_json(POOL_ANALYSES / "example_trajectory.json")
    crossed_returns = load_json(POOL_ANALYSES / "crossed_returns.json.gz")

    split_y = bot + 0.785 * (top - bot)
    gap_y = 0.036
    axa = fig.add_axes([left, bot, width, split_y - bot])
    axa_hi = fig.add_axes([left, split_y + gap_y, width, top - split_y - gap_y], sharex=axa)

    for ax in (axa, axa_hi):
        style(ax, grid="y")

    st = {(s["candidate"], s["epoch"]): s for s in pdata["dtd_all_states"]}
    cands = sorted({s["candidate"] for s in pdata["dtd_all_states"]})
    e5 = sorted(cands, key=lambda c: st[(c, 5)]["raw_NLL"])
    top8 = e5[:8]
    top3 = sorted(top8, key=lambda c: st[(c, 10)]["raw_NLL"])[:3]
    aim8 = "dtd__aimv2_l__R1_lora8_5e4__s0"

    yhi_main = 27.4
    for c in cands:
        last = 20 if c in top3 else (10 if c in top8 else 5)
        rungs = [e for e in (5, 10, 20) if e <= last]
        ry = [st[(c, e)]["test_error_pp"] for e in rungs]
        target_ax = axa_hi if ry[0] > yhi_main else axa
        if last > 5 and target_ax is axa:
            eps = np.arange(5, last + 1)
            yv = [st[(c, e)]["test_error_pp"] for e in eps]
            axa.plot(eps, yv, color=C_LINE, lw=0.78, zorder=1)
        target_ax.scatter(rungs, ry, s=12, color="#8E99A6", lw=0, zorder=2)

    eps_full = np.arange(5, 21)
    axa.plot(eps_full, [st[(aim8, e)]["test_error_pp"] for e in eps_full],
             color="#5B6570", lw=1.0, ls=(0, (1.7, 1.4)), zorder=2)

    rec = {(r["scope"], r["return_rule"]): r for r in crossed_returns["vision"]
           if r["task"] == "dtd" and r["seed"] == 0 and r["history"] == "raw_NLL"}
    picks = [
        ("raw log-loss", rec[("all_reported", "raw_NLL")], C_RAW),
        ("final survivors", rec[("survivor_cap", "raw_NLL")], C_SURV),
        ("cal. log-loss", rec[("all_reported", "xfit_TS_NLL")], C_TSN),
        ("cal. Brier", rec[("all_reported", "xfit_TS_Brier_same_beta")], C_TSB),
    ]
    for lab, r, col in picks:
        axa.scatter([r["action"]["step"]], [r["test_error_pp"]], s=42, facecolor=col,
                    edgecolor="white", lw=0.9, zorder=5)

    kx, ky, dy = 11.25, 26.25, 1.38
    for idx, (lab, r, col) in enumerate(picks):
        y = ky - idx * dy
        axa.scatter([kx], [y], s=18, color=col, edgecolor="white", lw=0.45, zorder=6)
        axa.text(kx + 0.52, y, lab, fontsize=6.1, color=col, va="center", ha="left",
                 fontweight="bold" if idx in (0, 3) else "normal")
        axa.text(20.65, y, f"{r['test_error_pp']:.1f}%", fontsize=6.1, color=col, va="center",
                 ha="right", fontweight="bold" if idx in (0, 3) else "normal")

    y_cont = ky - 4.02 * dy
    axa.plot([kx - 0.35, kx + 0.35], [y_cont, y_cont], color="#5B6570", lw=1.0, ls=(0, (1.7, 1.4)))
    axa.text(kx + 0.52, y_cont, "pruned r8, full run", fontsize=5.7, color="#5B6570", va="center", ha="left")

    axa.text(10.0, 14.95, "pruned r16 (ep 10)", fontsize=5.8, color=C_TSB,
             ha="center", va="center", fontweight="bold")
    axa.set_xlim(4.2, 20.95)
    axa.set_ylim(14.2, yhi_main)
    axa.set_xticks([5, 10, 15, 20])
    axa.set_yticks([16, 19, 22, 25])
    axa.set_xlabel("training epoch")
    axa.set_ylabel("test error (%)")
    axa.yaxis.set_label_coords(-0.115, 0.60)

    axa_hi.set_ylim(35.2, 44.2)
    axa_hi.set_yticks([40])
    axa_hi.tick_params(axis="x", length=0)
    plt.setp(axa_hi.get_xticklabels(), visible=False)
    axa_hi.spines["bottom"].set_visible(False)
    axa_hi.text(5.55, 39.7, "5 high-LR runs (36.8–42.6%)", fontsize=5.5,
                color=C_MUTE, va="center", ha="left")
    break_marks(axa_hi, axa)
    axa_hi.set_title("(a) DTD replay (35 evaluated checkpoints)")


def _search_summary(v_blocks, l_blocks):
    v_nat = float(np.mean([b["raw_NLL"]["archive"]["all_evaluated"]["returns"]["native"]["test_error_pp"] for b in v_blocks.values()]))
    v_cll = float(np.mean([b["raw_NLL"]["archive"]["all_evaluated"]["returns"]["cal_NLL"]["test_error_pp"] for b in v_blocks.values()]))
    v_ve = float(np.mean([b["raw_NLL"]["archive"]["all_evaluated"]["returns"]["val_error"]["test_error_pp"] for b in v_blocks.values()]))
    v_cb = float(np.mean([b["raw_NLL"]["archive"]["all_evaluated"]["returns"]["cal_Brier"]["test_error_pp"] for b in v_blocks.values()]))
    v_new = float(np.mean([b["cal_Brier"]["archive"]["all_evaluated"]["returns"]["native"]["test_error_pp"] for b in v_blocks.values()]))

    l_nat = float(np.mean([b["raw_nll"]["native"]["test_error_pp"] for b in l_blocks.values()]))
    l_cll = float(np.mean([b["raw_nll"]["all_evaluated"]["picks"]["cal_nll"]["test_error_pp"] for b in l_blocks.values()]))
    l_ve = float(np.mean([b["raw_nll"]["all_evaluated"]["picks"]["val_err_pp"]["test_error_pp"] for b in l_blocks.values()]))
    l_cb = float(np.mean([b["raw_nll"]["all_evaluated"]["picks"]["cal_brier"]["test_error_pp"] for b in l_blocks.values()]))
    l_new = float(np.mean([b["cal_brier"]["native"]["test_error_pp"] for b in l_blocks.values()]))

    return dict(
        v=dict(nat=v_nat, cll=v_cll, ve=v_ve, cb=v_cb, new=v_new),
        l=dict(nat=l_nat, cll=l_cll, ve=l_ve, cb=l_cb, new=l_new),
    )


# ===========================================================================
# FIGURE 1 — OPTION 1: True Zero-Origin Bars + Shaded Recoverable Band
# ===========================================================================



# ===========================================================================
# FIGURE 1 — OPTION 2: Zero-Origin Accuracy Recovered (pp) Grouped Bars
# ===========================================================================



# ===========================================================================
# FIGURE 1 — OPTION 3: 6-Benchmark + Mean Paired Bar & Marker Bridge
# ===========================================================================
def make_fig1(v_blocks, l_blocks):
    s = _search_summary(v_blocks, l_blocks)
    fig = plt.figure(figsize=(FULL, 2.34))
    bot, top = 0.205, 0.845
    draw_fig1_panel_a(fig, left=0.058, bot=bot, width=0.345, top=top)

    axb = fig.add_axes([0.566, bot, 0.418, top - bot])
    style(axb, grid="x")

    rows = []
    for ds, lab in [("dermamnist", "DermaMNIST"), ("dtd", "DTD"), ("eurosat", "EuroSAT")]:
        bs = [b for (d, bb, pr, sd), b in v_blocks.items() if d == ds]
        nat = np.mean([b["raw_NLL"]["archive"]["all_evaluated"]["returns"]["native"]["test_error_pp"] for b in bs])
        rcb = np.mean([b["raw_NLL"]["archive"]["all_evaluated"]["returns"]["cal_Brier"]["test_error_pp"] for b in bs])
        ncb = np.mean([b["cal_Brier"]["archive"]["all_evaluated"]["returns"]["native"]["test_error_pp"] for b in bs])
        rows.append((lab, rcb - nat, ncb - nat, f"{nat:.1f}" + r"$\rightarrow$" + f"{rcb:.1f}%", False))
    rows.append(("Vision mean (54 pairs)", s["v"]["cb"] - s["v"]["nat"], s["v"]["new"] - s["v"]["nat"],
                 f"{s['v']['nat']:.2f}" + r"$\rightarrow$" + f"{s['v']['cb']:.2f}%", True))

    for tk, lab in [("openbookqa", "OpenBookQA"), ("arc_challenge", "ARC-Challenge"), ("medqa", "MedQA")]:
        bs = [b for (t, md, sd), b in l_blocks.items() if t == tk]
        nat = np.mean([b["raw_nll"]["native"]["test_error_pp"] for b in bs])
        rcb = np.mean([b["raw_nll"]["all_evaluated"]["picks"]["cal_brier"]["test_error_pp"] for b in bs])
        ncb = np.mean([b["cal_brier"]["native"]["test_error_pp"] for b in bs])
        rows.append((lab, rcb - nat, ncb - nat, f"{nat:.1f}" + r"$\rightarrow$" + f"{rcb:.1f}%", False))
    rows.append(("Language mean (18 pairs)", s["l"]["cb"] - s["l"]["nat"], s["l"]["new"] - s["l"]["nat"],
                 f"{s['l']['nat']:.2f}" + r"$\rightarrow$" + f"{s['l']['cb']:.2f}%", True))

    ys = np.array([7.25, 6.35, 5.45, 4.40, 3.05, 2.15, 1.25, 0.20])
    axb.axvspan(-3.9, 0.0, color=BG_GOOD, alpha=0.52, lw=0, zorder=0)
    axb.axvline(0.0, color=C_INK, lw=0.65, zorder=2)
    axb.axhline(3.72, color=C_LINE, lw=0.75, ls="--", zorder=1)

    for y, (lab, d_res, d_new, txt_err, is_mean) in zip(ys, rows):
        col = C_TSB_DARK if is_mean else C_TSB
        h = 0.55 if is_mean else 0.43
        axb.barh(y, d_res, height=h, color=col, alpha=0.92 if is_mean else 0.78, lw=0, zorder=3)
        axb.scatter([d_new], [y], marker="D", s=23 if is_mean else 17,
                    facecolor="white", edgecolor=C_INK if is_mean else C_SURV, lw=1.05, zorder=5)
        axb.text(1.92, y, txt_err, fontsize=5.5, color=C_INK if is_mean else C_MUTE,
                 va="center", ha="right", fontweight="bold" if is_mean else "normal")

    axb.text(1.92, 7.92, r"raw $\rightarrow$ reselected", fontsize=5.2, color=C_MUTE,
             va="center", ha="right", style="italic")

    axb.set_yticks(ys)
    axb.set_yticklabels([r[0] for r in rows], fontsize=5.9)
    for tick_lbl, (_, _, _, _, is_mean) in zip(axb.get_yticklabels(), rows):
        if is_mean:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(C_INK)
    axb.tick_params(axis="y", length=0, pad=3.0)
    axb.spines["left"].set_visible(False)

    axb.add_patch(mpl.patches.Rectangle((-3.74, 0.95), 0.28, 0.36, color=C_TSB, lw=0, zorder=4))
    axb.text(-3.38, 1.13, "Reselect cal. Brier", fontsize=5.6,
             color=C_TSB_DARK, va="center", fontweight="bold")
    axb.scatter([-3.60], [0.35], marker="D", s=19, facecolor="white", edgecolor=C_INK, lw=1.0, zorder=5)
    axb.text(-3.38, 0.35, "Fresh cal. Brier search", fontsize=5.6, color=C_INK, va="center")

    axb.set_xlim(-3.88, 2.02)
    axb.set_ylim(-0.38, 8.20)
    axb.set_xticks([-3, -2, -1, 0])
    set_minus_ticks(axb, "x")
    axb.set_xlabel("change in test error vs. native raw log-loss (pp)")
    axb.set_title("(b) Recovery across 6 benchmarks (72 search pairs)")
    save(fig, "fig1_overview")


# ===========================================================================
# FIGURE 1 — OPTION 4: All 72 Search Blocks Sorted Waterfall + Mean Lines
# ===========================================================================



# ===========================================================================
# FIGURE 2: 4 Analytical Panels for Section 2 (Zero Error Bars, Full Polish)
# ===========================================================================
def make_fig2(vision_searches, language_searches, v_blocks, l_blocks):
    proposals = load_json(POOL_ANALYSES / "proposal_series.json")

    fig = plt.figure(figsize=(FULL, 2.38))
    bot, top = 0.205, 0.85
    axa = fig.add_axes([0.060, bot, 0.188, top - bot])
    axb = fig.add_axes([0.312, bot, 0.175, top - bot])
    axc_top = fig.add_axes([0.552, 0.57, 0.195, top - 0.57])
    axc_bot = fig.add_axes([0.552, bot, 0.195, 0.245])
    axd = fig.add_axes([0.812, bot, 0.178, top - bot])

    style(axa, grid="both")
    axa.axhspan(-0.5, 0.5, color=BG_GOOD, alpha=0.58, lw=0, zorder=0)
    axa.axhline(0, color=C_TSB, lw=0.8, zorder=1)
    axa.axvline(0, color=C_ZERO, lw=0.55, zorder=1)
    # The diagonal stops below the legend so no label sits on it.
    axa.plot([-1.6, 1.30], [-1.6, 1.30], color=C_MUTE, lw=0.65, ls=":", zorder=1)

    t_styles = [
        ("dermamnist", "DermaMNIST", C_RAW, "o"),
        ("dtd", "DTD", C_TSN, "s"),
        ("eurosat", "EuroSAT", C_ERR, "^"),
    ]
    all_gn, all_gc = [], []
    for tk, lab, col, mk in t_styles:
        gn, gc = [], []
        for (ds, bb, pr, sd), b in v_blocks.items():
            if ds == tk:
                gn.append(b["raw_NLL"]["archive"]["all_evaluated"]["returns"]["native"]["test_error_pp"]
                          - b["cal_Brier"]["archive"]["all_evaluated"]["returns"]["native"]["test_error_pp"])
                gc.append(b["raw_NLL"]["archive"]["all_evaluated"]["returns"]["cal_Brier"]["test_error_pp"]
                          - b["cal_Brier"]["archive"]["all_evaluated"]["returns"]["cal_Brier"]["test_error_pp"])
        all_gn.extend(gn)
        all_gc.extend(gc)
        axa.scatter(gn, gc, marker=mk, s=16, color=col, edgecolor="white", lw=0.35,
                    alpha=0.88, zorder=3, label=lab)

    axa.scatter([np.mean(all_gn)], [np.mean(all_gc)], marker="D", s=34, facecolor=C_TSB,
                edgecolor=C_INK, lw=0.85, zorder=5)
    axa.text(6.42, 0.34, "±0.5 pp", fontsize=5.1, color=C_TSB_DARK, ha="right", va="bottom", style="italic")
    axa.text(3.95, -1.24, r"mean: $+1.79 \rightarrow +0.10$ pp", fontsize=5.5, color=C_INK,
             ha="center", va="center", fontweight="bold")
    axa.text(1.42, 1.30, "$y = x$", fontsize=5.5, color=C_MUTE, ha="left", va="center")
    axa.legend(loc="upper left", frameon=False, fontsize=5.4, handletextpad=0.2, borderaxespad=0.15)
    axa.set_xlim(-1.6, 6.6)
    axa.set_ylim(-1.6, 2.35)
    axa.set_xticks([0, 2, 4, 6])
    axa.set_yticks([-1, 0, 1, 2])
    set_minus_ticks(axa, "y")
    axa.set_xlabel("native gap (pp)")
    axa.set_ylabel("common-rule gap (pp)")
    axa.set_title("(a) Gap across 54 pairs")

    style(axb, grid="y")
    ser = proposals["vision_proposal_series"]["lr_proposal_series"]
    for key, col, ls, lab in [
        ("smac_rf", C_RAW, "-", "SMAC"),
        ("optuna_tpe", C_TSN, (0, (3.0, 1.3)), "TPE"),
        ("random_sh", C_SURV, (0, (1.1, 1.2)), "Random"),
    ]:
        a = np.array(ser[key + "__raw_NLL"]["rolling7_median_lr"])
        b = np.array(ser[key + "__val_error"]["rolling7_median_lr"])
        idx = np.array(ser[key + "__raw_NLL"]["proposal_idx"])
        axb.plot(idx, a / b, color=col, ls=ls, lw=1.25, zorder=3, label=lab)

    for pr_key, col, mk in [("smac_rf", C_RAW, "o"), ("optuna_tpe", C_TSN, "s")]:
        ratios = [b["raw_NLL"]["archive"]["all_evaluated"]["returns"]["native"]["lr"]
                  / b["val_error"]["archive"]["all_evaluated"]["returns"]["native"]["lr"]
                  for (ds, bb, pr, sd), b in v_blocks.items() if pr == pr_key]
        med_r = float(np.median(ratios))
        axb.scatter([42.6], [med_r], marker=mk, s=15, facecolor="white", edgecolor=col, lw=0.95, zorder=5)
    axb.text(42.6, 0.50, "sel.", fontsize=4.9, color=C_MUTE, ha="center", va="bottom", style="italic")

    axb.axhline(1.0, color=C_ZERO, lw=0.6, zorder=1)
    axb.axvspan(0.5, 8.5, color="#F2F4F7", lw=0, zorder=0)
    axb.text(4.6, 0.26, "warm-up", fontsize=5.5, color=C_MUTE, ha="center", va="center", rotation=90)
    axb.legend(loc="upper right", frameon=False, fontsize=5.6, handlelength=1.6, borderaxespad=0.15)
    axb.set_yscale("log")
    axb.set_ylim(0.125, 2.1)
    axb.set_yticks([0.125, 0.25, 0.5, 1.0, 2.0])
    axb.set_yticklabels(["1/8", "1/4", "1/2", "1", "2"])
    axb.minorticks_off()
    axb.set_xlim(0.5, 44.5)
    axb.set_xticks([1, 20, 40])
    axb.set_xlabel("proposal index")
    axb.set_ylabel("LR ratio (raw LL / VE)")
    axb.set_title("(b) Online LR steering")

    vis_raw_arch = [h for h in vision_searches["histories"] if h["cell"]["monitor"] == "raw_NLL"]
    lm_raw_arch = [r for r in language_searches["results"] if r["monitor"] == "raw_nll"]

    style(axc_top, grid="y")
    vx = np.arange(3)
    bw = 0.23
    for j, (rule, col, lab) in enumerate([
        ("raw_NLL", C_RAW, "raw LL"),
        ("val_error", C_ERR, "VE"),
        ("cal_Brier", C_TSB, "Brier"),
    ]):
        eps = [h["archive"]["all_evaluated"]["returns"][rule]["epoch"] for h in vis_raw_arch]
        n = len(eps)
        shares = [100 * sum(e <= 5 for e in eps) / n,
                  100 * sum(5 < e < 20 for e in eps) / n,
                  100 * sum(e == 20 for e in eps) / n]
        axc_top.bar(vx + (j - 1) * bw, shares, width=bw * 0.90, color=col, lw=0, zorder=3, label=lab)

    axc_top.set_ylim(0, 108)
    axc_top.set_yticks([0, 50, 80])
    axc_top.set_yticklabels(["0%", "50%", "80%"], fontsize=5.8)
    axc_top.set_xlim(-0.5, 2.5)
    axc_top.set_xticks(vx)
    axc_top.set_xticklabels(["≤5", "8–16", "20 ep"], fontsize=5.8)
    axc_top.tick_params(axis="x", length=0, pad=1.5)
    axc_top.text(0.02, 0.80, "Vision (54)", transform=axc_top.transAxes,
                 fontsize=5.8, fontweight="bold", color=C_INK)
    axc_top.legend(loc="upper right", ncol=3, frameon=False, fontsize=5.2,
                   handlelength=0.8, handletextpad=0.25, columnspacing=0.45, borderaxespad=0.1)
    axc_top.set_title("(c) Selected rung")

    style(axc_bot, grid="y")
    lx = np.arange(4)
    bw_l = 0.19
    for j, (rule, col, hat) in enumerate([
        ("native", C_SURV, "///"),
        ("raw_nll", C_RAW, None),
        ("val_err_pp", C_ERR, None),
        ("cal_brier", C_TSB, None),
    ]):
        buds = ([r["native"]["budget"] for r in lm_raw_arch] if rule == "native"
                else [r["all_evaluated"]["picks"][rule]["budget"] for r in lm_raw_arch])
        n = len(buds)
        shares = [100 * sum(b == s for b in buds) / n for s in (64, 128, 256, 512)]
        xpos = lx + (j - 1.5) * bw_l
        if hat:
            axc_bot.bar(xpos, shares, width=bw_l * 0.90, facecolor="#F3F4F6",
                        edgecolor=col, lw=0.8, hatch=hat, zorder=3)
        else:
            axc_bot.bar(xpos, shares, width=bw_l * 0.90, color=col, lw=0, zorder=3)

    axc_bot.text(1 - 0.5 * bw_l, 103, "18/18", fontsize=5.3, color=C_RAW, fontweight="bold", ha="center")
    axc_bot.text(2 - 1.5 * bw_l, 103, "native", fontsize=5.2, color=C_SURV, fontweight="bold", ha="center")
    axc_bot.set_ylim(0, 122)
    axc_bot.set_yticks([0, 50, 100])
    axc_bot.set_yticklabels(["0%", "50%", "100%"], fontsize=5.8)
    axc_bot.set_xlim(-0.55, 3.55)
    axc_bot.set_xticks(lx)
    axc_bot.set_xticklabels(["64", "128", "256", "512"], fontsize=5.9)
    axc_bot.set_xlabel("Language budget (updates)")
    axc_bot.text(0.02, 0.76, "Lang. (18)", transform=axc_bot.transAxes,
                 fontsize=5.8, fontweight="bold", color=C_INK)

    style(axd, grid="y")
    axd.axhspan(-1.35, 0, color=BG_GOOD, alpha=0.58, lw=0, zorder=0)
    axd.axhline(0, color=C_INK, lw=0.65, zorder=2)

    v_rules = [("raw_NLL", C_RAW), ("cal_NLL", C_TSN), ("val_error", C_ERR), ("cal_Brier", C_TSB)]
    l_rules = [("raw_nll", C_RAW), ("cal_nll", C_TSN), ("val_err_pp", C_ERR), ("cal_brier", C_TSB)]

    bw_d = 0.175
    rng = np.random.default_rng(7)
    for j, (rk, col) in enumerate(v_rules):
        x = 0.0 + (j - 1.5) * bw_d
        per_t = []
        for ds in ("dermamnist", "dtd", "eurosat"):
            per_t.append(np.mean([
                b["raw_NLL"]["archive"]["all_evaluated"]["returns"][rk]["test_error_pp"]
                - b["raw_NLL"]["archive"]["final_only"]["returns"][rk]["test_error_pp"]
                for (d, bb, pr, sd), b in v_blocks.items() if d == ds
            ]))
        axd.bar(x, float(np.mean(per_t)), width=bw_d * 0.88, color=col, alpha=0.90, lw=0, zorder=3)
        axd.scatter(x + rng.uniform(-0.028, 0.028, len(per_t)), per_t, s=7.5,
                    facecolor="white", edgecolor=C_INK, lw=0.45, zorder=4)

    for j, (rk, col) in enumerate(l_rules):
        x = 1.0 + (j - 1.5) * bw_d
        per_t = []
        for tk in ("arc_challenge", "openbookqa", "medqa"):
            per_t.append(np.mean([
                b["raw_nll"]["all_evaluated"]["picks"][rk]["test_error_pp"]
                - b["raw_nll"]["cap_only"]["picks"][rk]["test_error_pp"]
                for (t, md, sd), b in l_blocks.items() if t == tk
            ]))
        axd.bar(x, float(np.mean(per_t)), width=bw_d * 0.88, color=col, alpha=0.90, lw=0, zorder=3)
        axd.scatter(x + rng.uniform(-0.028, 0.028, len(per_t)), per_t, s=7.5,
                    facecolor="white", edgecolor=C_INK, lw=0.45, zorder=4)

    for j, (lab, col) in enumerate([("raw LL", C_RAW), ("cal. LL", C_TSN),
                                    ("val. err.", C_ERR), ("cal. Brier", C_TSB)]):
        axd.text(-0.42, -0.58 - j * 0.175, lab, fontsize=5.5, color=col,
                 fontweight="bold" if j in (0, 3) else "normal", va="center")

    axd.set_xlim(-0.47, 1.47)
    axd.set_ylim(-1.32, 0.88)
    axd.set_xticks([0.0, 1.0])
    axd.set_xticklabels(["Vision", "Language"], fontsize=6.4)
    axd.tick_params(axis="x", length=0, pad=2.0)
    axd.set_yticks([-1.0, -0.5, 0.0, 0.5])
    set_minus_ticks(axd, "y", "{:.1f}")
    axd.set_ylabel("all minus final rung (pp)")
    axd.set_title("(d) Keeping all rungs")

    save(fig, "fig2_search_archives")


# ===========================================================================
# FIGURE 3: 4 Mechanism Panels for Section 3 (Exact 13/18 & Explicit STL-10 x25)
# ===========================================================================
def _H(p):
    return -p * np.log(p) - (1 - p) * np.log(1 - p)


def _sig(u):
    return 1.0 / (1.0 + np.exp(-u))


def _prop_witness(q, e, eps, M):
    def dL(b):
        return (1 - eps) * (_sig(b) - (1 - e)) + eps * M * _sig(M * b)
    lo, hi = 1e-6, 20.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if dL(mid) < 0 else (lo, mid)
    b = 0.5 * (lo + hi)
    LB = ((1 - eps) * (1 - e) * np.log1p(np.exp(-b))
          + (1 - eps) * e * np.log1p(np.exp(b))
          + eps * (M * b + np.log1p(np.exp(-M * b))))
    BB = 2 * (1 - eps) * ((1 - e) * _sig(-b) ** 2 + e * _sig(b) ** 2) + 2 * eps * _sig(M * b) ** 2
    return LB - _H(q), BB - 2 * q * (1 - q)


def make_fig3():
    cif = load_json(POOL_ANALYSES / "cifar_repetition_matched.json")
    tail_summary = load_json(POOL_ANALYSES / "aligned_tail.json")
    search_tail = load_json(EXP_DIR / "vision_tail_comparison.json")

    fig = plt.figure(figsize=(FULL, 2.38))
    bot, top = 0.205, 0.85
    axa = fig.add_axes([0.092, bot, 0.168, top - bot])
    axb = fig.add_axes([0.325, bot, 0.175, top - bot])
    axc = fig.add_axes([0.566, bot, 0.175, top - bot])
    axd = fig.add_axes([0.808, bot, 0.182, top - bot])

    style(axa, grid="x")
    eff = defaultdict(dict)
    with open(POOL_ANALYSES / "mechanism_task_effects.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["metric"] == "within_candidate_penalty_pp":
                eff[r["task"]][r["monitor"]] = float(r["mean_value"])
    tasks = sorted(eff, key=lambda t: eff[t]["nll"])
    for k, t in enumerate(tasks):
        a_val, b_val = eff[t]["nll"], eff[t]["scale_frozen_ep1"]
        axa.barh(k, a_val, height=0.76, color="#E9B3AC", lw=0, zorder=2)
        axa.barh(k, b_val, height=0.36, color=C_RBR, lw=0, zorder=3)

    axa.set_yticks(range(len(tasks)))
    axa.set_yticklabels([TASK_NAME[t] for t in tasks], fontsize=5.8)
    axa.tick_params(axis="y", length=0, pad=1.5)
    axa.spines["left"].set_visible(False)
    axa.set_ylim(-0.6, len(tasks) - 0.35)
    axa.set_xlim(0, 4.75)
    axa.set_xticks([0, 2, 4])
    ma = np.mean([eff[t]["nll"] for t in tasks])
    mb = np.mean([eff[t]["scale_frozen_ep1"] for t in tasks])
    kx = 1.60
    axa.add_patch(mpl.patches.Rectangle((kx, 3.85), 0.34, 0.65, color="#E9B3AC", lw=0))
    axa.text(kx + 0.45, 4.18, "raw log-loss", fontsize=5.6, color=C_RAW, va="center")
    axa.add_patch(mpl.patches.Rectangle((kx, 2.95), 0.34, 0.38, color=C_RBR, lw=0))
    axa.text(kx + 0.45, 3.14, "norm rescaled", fontsize=5.6, color=C_RBR, va="center", fontweight="bold")
    axa.text(kx, 1.82, f"mean {ma:.1f} " + r"$\rightarrow$" + f" {mb:.1f} pp\n(same predictions)", fontsize=5.5,
             color=C_INK, va="center", linespacing=1.0)
    axa.set_xlabel("early-stop loss (pp)")
    axa.set_title("(a) Rescaled logits")

    style(axb, grid="y")
    for p in cif["pairs"]:
        for arm, col in (("n45000", C_ERR), ("n2000", C_RAW)):
            bs = p[arm]["beta_star"]
            u = np.array(sorted(int(k) for k in bs))
            b = np.array([bs[str(k)] for k in u])
            axb.plot(u, b, color=col, lw=0.85, alpha=0.78, zorder=3 if arm == "n2000" else 2)
            if arm == "n2000" and p[arm]["t_raw"] < p[arm]["cap"]:
                tr_ = p[arm]["t_raw"]
                axb.scatter([tr_], [bs[str(tr_)]], s=14, color=C_RAW, edgecolor="white", lw=0.5, zorder=5)

    axb.axhline(1.0, color=C_ZERO, lw=0.65, ls="--", zorder=1)
    axb.set_yscale("log")
    axb.set_ylim(0.46, 2.05)
    axb.set_yticks([0.5, 1.0, 2.0])
    axb.set_yticklabels(["0.5", "1", "2"])
    axb.minorticks_off()
    axb.set_xlim(0, 1290)
    axb.set_xticks([0, 600, 1200])
    axb.text(1260, 1.86, "fresh (×1)", fontsize=5.8, color=C_ERR, ha="right", va="center", fontweight="bold")
    axb.text(1260, 1.58, "2,000 × 20", fontsize=5.8, color=C_RAW, ha="right", va="center", fontweight="bold")
    axb.scatter([880], [1.36], s=13, color=C_RAW, edgecolor="white", lw=0.45)
    axb.text(1260, 1.36, "raw stop", fontsize=5.6, color=C_RAW, ha="right", va="center")
    axb.set_xlabel("updates (CIFAR-100)")
    axb.set_ylabel(r"calibrating $\beta^*$")
    axb.set_title("(b) Repeated vs. fresh")

    style(axc, grid="y")
    q, e = 0.10, 0.08
    k = np.linspace(0.0, 0.165, 400)
    dn = _H(e + k) - _H(q)
    db = 2 * (e * (1 - e) + k ** 2) - 2 * q * (1 - q)
    k1, k2 = q - e, np.sqrt((q - e) * (1 - q - e))

    axc.axvspan(k1, k2, color=BG_GOOD, lw=0, zorder=0)
    axc.axhline(0, color=C_ZERO, lw=0.6, zorder=1)
    axc.plot(k, dn, color=C_TSN, lw=1.45, zorder=3)
    axc.plot(k, db, color=C_TSB, lw=1.45, zorder=3)

    wn, wb = _prop_witness(q, e, 0.01, 4.0)
    axc.plot([0.04, 0.04], [wb, wn], color=C_INK, lw=0.6, ls=":", zorder=2)
    axc.scatter([0.04], [wn], s=18, color=C_TSN, edgecolor="white", lw=0.5, zorder=5)
    axc.scatter([0.04], [wb], s=18, color=C_TSB, edgecolor="white", lw=0.5, zorder=5)
    # Labels sit in empty space, at least ~4 pt from every curve, line and dot.
    axc.text(0.0495, 0.0195, r"$\epsilon=0.01,\ M=4$", fontsize=5.4, color=C_INK, ha="left", va="center")
    axc.text(0.1035, 0.1215, "log-loss", fontsize=6.1, color=C_TSN, fontweight="bold", ha="left", va="center")
    axc.text(0.1335, -0.0215, "Brier", fontsize=6.1, color=C_TSB, fontweight="bold", ha="left", va="center")
    axc.text(0.5 * (k1 + k2), -0.062, "they disagree", fontsize=5.6, color=C_TSB,
             ha="center", va="center", style="italic")
    axc.set_xlim(0, 0.165)
    axc.set_ylim(-0.078, 0.14)
    axc.set_xticks([0, 0.05, 0.10, 0.15])
    axc.set_yticks([-0.05, 0, 0.05, 0.10])
    set_minus_ticks(axc, "y", "{:.2f}")
    axc.set_xlabel(r"tail load $\kappa = \epsilon M$")
    axc.set_ylabel(r"calibrated score ($B - A$)")
    axc.set_title("(c) Proposition 1")

    style(axd, grid=None)
    xlo, xhi, ylo, yhi = -72, 22, -14, 114
    axd.add_patch(mpl.patches.Rectangle((xlo, 0), -xlo, yhi, color=BG_GOOD, zorder=0, lw=0))
    axd.axhline(0, color=C_ZERO, lw=0.55, zorder=1)
    axd.axvline(0, color=C_ZERO, lw=0.55, zorder=1)

    s_dx, s_dy = [], []
    s_strict = 0
    for h in search_tail["histories"]:
        if h["same_pick"]:
            continue
        pa, pb = h["picks"]["cal_NLL"], h["picks"]["cal_Brier"]
        dx_ = 100.0 * (pb["val_wrong"] - pa["val_wrong"]) / max(pa["val_wrong"], 1)
        la = pa["val_wrong_nll_nats"] / max(pa["val_wrong"], 1)
        lb = pb["val_wrong_nll_nats"] / max(pb["val_wrong"], 1)
        dy_ = 100.0 * (lb - la) / la
        s_dx.append(dx_)
        s_dy.append(dy_)
        if dx_ < 0 and dy_ > 0:
            s_strict += 1
    axd.scatter(s_dx, s_dy, marker="o", s=12.5, color=C_TSB, alpha=0.68, edgecolor="white",
                lw=0.3, zorder=3, label=f"searches ({s_strict}/58)")

    p_dx, p_dy = [], []
    p_strict = 0
    for p in tail_summary["vision"]["panels"]:
        if p["same_state"]:
            continue
        ma_, mb_ = p["ts_nll_metrics"], p["ts_brier_metrics"]
        dx_ = 100.0 * (mb_["val_err_pp"] - ma_["val_err_pp"]) / ma_["val_err_pp"]
        dy_ = 100.0 * (mb_["wrong_oof_nll"] - ma_["wrong_oof_nll"]) / ma_["wrong_oof_nll"]
        p_dx.append(dx_)
        p_dy.append(dy_)
        if dx_ < 0 and dy_ > 0:
            p_strict += 1

    p_dx = np.array(p_dx)
    p_dy = np.array(p_dy)
    clip = p_dy > yhi
    axd.scatter(p_dx[~clip], p_dy[~clip], marker="^", s=16, facecolor="white", edgecolor=C_ERR,
                lw=0.85, zorder=4, label=f"pools ({p_strict}/18)")
    if clip.any():
        axd.scatter(p_dx[clip], np.full(clip.sum(), yhi - 6.5), marker=r"$\uparrow$",
                    s=28, color=C_ERR, lw=0, zorder=5)
        axd.text(xlo + 3.0, yhi - 17.5, r"STL-10 (2), $\times$25", fontsize=5.3,
                 color=C_ERR, va="center", ha="left", fontweight="bold")

    axd.text(xlo + 3.0, 66, "Brier pick:\nfewer errors,\neach costlier", fontsize=5.6,
             color=C_TSB, va="center", ha="left", linespacing=0.94, fontweight="bold")
    axd.legend(loc="lower left", frameon=False, fontsize=5.3, handletextpad=0.15, borderaxespad=0.1)
    axd.set_xlim(xlo, xhi)
    axd.set_ylim(ylo, yhi)
    axd.set_xticks([-60, -30, 0, 20])
    set_minus_ticks(axd, "x")
    axd.set_yticks([0, 50, 100])
    axd.set_xlabel("change in val. errors (%)")
    axd.set_ylabel("change in loss / error (%)")
    axd.set_title("(d) Error–severity trade")

    save(fig, "fig3_mechanisms")


# ===========================================================================
# FIGURE 4: 3 Decision-Science Panels (ZERO Error-Bar Whiskers, Sleek Polish)
# ===========================================================================
def make_fig4():
    validation_size = load_json(EXP_DIR / "validation_size.json")
    vsupp = load_json(POOL_ANALYSES / "vision_pool_design.json")

    fig = plt.figure(figsize=(FULL, 2.38))
    bot, top = 0.215, 0.85
    axa = fig.add_axes([0.072, bot, 0.240, top - bot])
    axb = fig.add_axes([0.392, bot, 0.246, top - bot])
    axc = fig.add_axes([0.722, bot, 0.266, top - bot])

    # ------------------------------------------------------------------ (a)
    style(axa, grid="y")
    axa.axhspan(-0.70, 0, color=BG_GOOD, alpha=0.52, lw=0, zorder=0)
    axa.axvspan(0.55, 3.45, color="#EBF3F9", alpha=0.55, lw=0, zorder=0)
    axa.axhline(0, color=C_ZERO, lw=0.65, ls="--", zorder=1)
    axa.axvline(3.5, color=C_LINE, lw=0.75, ls="--", zorder=1)

    arms = [
        ("within_1", "1 run"),
        ("homo_4_same_backbone", "1 × 4"),
        ("hetero_4_mixed_recipe", "4 × mix"),
        ("hetero_4_same_recipe", "4 × 1"),
        ("full_24", "6 × 4"),
    ]
    xs_a = np.arange(len(arms))
    m_all, m_nos = [], []
    for key, _ in arms:
        by_t = defaultdict(list)
        for p in vsupp["panel_results"]:
            ph = p["panel_hh"][key]
            by_t[p["task"]].append(ph["ts_brier_nllfit"]["err"] - ph["ts_nll"]["err"])
        m1, _ = cluster_mean_se(by_t)
        m2, _ = cluster_mean_se({t: v for t, v in by_t.items() if t != "sun397"})
        m_all.append(m1)
        m_nos.append(m2)

    bar_cols = ["#9AA5B1", "#7B8A9A", "#4C9A8B", C_TSB, C_TSB_DARK]
    for i, (x0, ym, yns, col) in enumerate(zip(xs_a, m_all, m_nos, bar_cols)):
        axa.bar(x0, ym, width=0.56, color=col, alpha=0.92, lw=0, zorder=3)
        axa.scatter([x0], [yns], marker="o", s=17, facecolor="white", edgecolor=C_ERR,
                    lw=1.0, zorder=5, label="without SUN397" if i == 0 else None)
        axa.text(x0, ym - 0.032, minus_fmt(ym, "{:.2f}"), fontsize=5.4,
                 color=C_INK if i < 2 else C_TSB_DARK, ha="center", va="top",
                 fontweight="bold" if i in (3, 4) else "normal")

    axa.text(2.0, 0.072, "four candidates each", fontsize=5.6, color=C_ERR,
             fontweight="bold", ha="center", va="center")
    axa.legend(loc="lower left", frameon=False, fontsize=5.6, handletextpad=0.25,
               borderaxespad=0.35)
    axa.set_xlim(-0.55, 4.55)
    axa.set_ylim(-0.70, 0.14)
    axa.set_xticks(xs_a)
    axa.set_xticklabels([a[1] for a in arms], fontsize=6.1)
    axa.tick_params(axis="x", length=0, pad=2.6)
    axa.set_yticks([-0.6, -0.4, -0.2, 0.0])
    set_minus_ticks(axa, "y", "{:.1f}")
    axa.set_xlabel("backbones × recipes in the pool")
    axa.set_ylabel("cal. Brier − cal. log-loss (pp)")
    axa.set_title("(a) Candidate composition")

    # ------------------------------------------------------------------ (b)
    style(axb, grid="y")
    axb.axhspan(-0.90, 0, color=BG_GOOD, alpha=0.52, lw=0, zorder=0)
    axb.axhline(0, color=C_ZERO, lw=0.65, ls="--", zorder=1)

    by_task = defaultdict(dict)
    for r in validation_size["summary"]["by_task"]:
        if r["domain"] == "vision":
            by_task[(r["design"], r["task"])] = r["means"]

    main_d = [("val_100", 0.0), ("val_250", 1.0), ("val_500", 1.8), ("full_val", 2.6)]
    x_main = np.array([x for _, x in main_d])
    x_2k = 3.55
    axb.axvline(3.08, color=C_LINE, lw=0.8, ls="--", zorder=1)
    axb.text(x_2k, 0.80, "val. + half\nof test", fontsize=5.4, color=C_MUTE,
             ha="center", va="center", linespacing=0.95)

    def get_pt(d, ref):
        td = {t: [by_task[(d, t)]["cal_Brier"]["test_error_pct"]
                  - by_task[(d, t)][ref]["test_error_pct"]]
              for (dd, t) in by_task if dd == d}
        return cluster_mean_se(td)

    for ref, col, mk, lab in [
        ("final_step_VE", C_SURV, "^", "final, val. error"),
        ("VE_latest", C_ERR, "s", "val. error"),
        ("cal_NLL", C_TSN, "o", "cal. log-loss"),
    ]:
        pts = [get_pt(d, ref) for d, _ in main_d]
        ym = np.array([p[0] for p in pts])
        ys = np.array([p[1] for p in pts])
        axb.fill_between(x_main, np.maximum(ym - ys, -0.88), ym + ys, color=col, alpha=0.14, lw=0, zorder=2)
        axb.plot(x_main, ym, color=col, lw=1.45, marker=mk, ms=3.8, mec="white", mew=0.45,
                 zorder=4, label=lab)
        m2k, s2k = get_pt("val_plus_half_test", ref)
        axb.plot([x_2k, x_2k], [max(m2k - s2k, -0.86), m2k + s2k],
                 color=col, alpha=0.22, lw=4.8, solid_capstyle="round", zorder=3)
        axb.scatter([x_2k], [m2k], marker=mk, s=24, facecolor="white", edgecolor=col, lw=1.15, zorder=5)

    axb.legend(loc="upper right", bbox_to_anchor=(0.745, 1.0), frameon=False,
               fontsize=5.6, handlelength=1.6, labelspacing=0.3, borderaxespad=0.2)
    axb.set_xlim(-0.28, 3.98)
    axb.set_ylim(-0.90, 0.98)
    axb.set_xticks([0.0, 1.0, 1.8, 2.6, x_2k])
    axb.set_xticklabels(["100", "250", "500", "1k", "≈2k"], fontsize=6.4)
    axb.set_yticks([-0.8, -0.4, 0.0, 0.4, 0.8])
    set_minus_ticks(axb, "y", "{:.1f}")
    axb.set_xlabel("validation examples per task")
    axb.set_ylabel("cal. Brier − rule (pp)")
    axb.set_title("(b) Validation size")

    # ------------------------------------------------------------------ (c)
    style(axc, grid="both")
    axc.axhline(0, color=C_ZERO, lw=0.65, ls="--", zorder=1)
    axc.axvline(0, color=C_ZERO, lw=0.65, ls="--", zorder=1)
    axc.add_patch(mpl.patches.Rectangle((-4.6, -15), 4.6, 15, color=BG_GOOD, alpha=0.55, lw=0, zorder=0))

    for d, mk, col in [
        ("full_val", "o", C_TSB),
        ("val_plus_half_test", "s", C_ERR),
    ]:
        rows = [r for r in validation_size["summary"]["by_task"] if r["domain"] == "vision" and r["design"] == d]
        for r in rows:
            t = r["tasks"][0]
            de = r["means"]["cal_Brier"]["test_error_pct"] - r["means"]["cal_NLL"]["test_error_pct"]
            dn = r["means"]["cal_Brier"]["test_cal_nll_mnats"] - r["means"]["cal_NLL"]["test_cal_nll_mnats"]
            is_sun = (t == "sun397")
            axc.scatter([de], [dn], marker=mk, s=28 if is_sun else 16,
                        facecolor=col if d == "full_val" else "white",
                        edgecolor=col, lw=1.05 if d != "full_val" else 0.4,
                        alpha=0.94 if is_sun else 0.80, zorder=5 if is_sun else 3)

    s1 = [r for r in validation_size["summary"]["by_task"] if r["domain"] == "vision" and r["design"] == "full_val" and r["tasks"] == ["sun397"]][0]
    s2 = [r for r in validation_size["summary"]["by_task"] if r["domain"] == "vision" and r["design"] == "val_plus_half_test" and r["tasks"] == ["sun397"]][0]
    x1 = s1["means"]["cal_Brier"]["test_error_pct"] - s1["means"]["cal_NLL"]["test_error_pct"]
    y1 = s1["means"]["cal_Brier"]["test_cal_nll_mnats"] - s1["means"]["cal_NLL"]["test_cal_nll_mnats"]
    x2 = s2["means"]["cal_Brier"]["test_error_pct"] - s2["means"]["cal_NLL"]["test_error_pct"]
    y2 = s2["means"]["cal_Brier"]["test_cal_nll_mnats"] - s2["means"]["cal_NLL"]["test_cal_nll_mnats"]
    axc.annotate("", xy=(x2, y2), xytext=(x1, y1),
                 arrowprops=dict(arrowstyle="->", color=C_INK, lw=0.7, ls=":", shrinkA=4, shrinkB=4),
                 zorder=4)
    # SUN397 label to the right of both of its points, clear of the arrow.
    axc.text(max(x1, x2) + 0.40, max(y1, y2) - 0.5, "SUN397: fewer errors,\nhigher log-loss",
             fontsize=5.5, color=C_INK, ha="left", va="top", linespacing=1.05, fontweight="bold")
    axc.text(-4.38, -12.0, "both improve", fontsize=5.5, color=C_TSB, style="italic", va="center")

    axc.scatter([], [], marker="o", s=18, facecolor=C_TSB, edgecolor=C_TSB, label="1,000 val.")
    axc.scatter([], [], marker="s", s=18, facecolor="white", edgecolor=C_ERR, lw=1.05, label="≈2,000 val.")
    axc.legend(loc="lower left", bbox_to_anchor=(0.0, 0.15), frameon=False, fontsize=5.6,
               handletextpad=0.25, labelspacing=0.35)

    axc.set_xlim(-4.55, 0.65)
    axc.set_ylim(-14.5, 31.0)
    axc.set_xticks([-4, -3, -2, -1, 0])
    set_minus_ticks(axc, "x")
    axc.set_yticks([-10, 0, 10, 20, 30])
    set_minus_ticks(axc, "y")
    axc.set_xlabel(r"$\Delta$ test error (pp)")
    axc.set_ylabel(r"$\Delta$ held-out log-loss (mnats)")
    axc.set_title("(c) Accuracy vs. log-loss")

    save(fig, "fig4_scope_and_boundaries")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--search-summaries", type=Path, required=True)
    parser.add_argument("--pool-analyses", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    EXP_DIR, POOL_ANALYSES = args.search_summaries, args.pool_analyses
    FIGS = args.output / "figs"
    FIGS.mkdir(parents=True, exist_ok=True)
    vision_searches, language_searches, v_blocks, l_blocks = load_real_searches()
    make_fig1(v_blocks, l_blocks)
    make_fig2(vision_searches, language_searches, v_blocks, l_blocks)
    make_fig3()
    make_fig4()
