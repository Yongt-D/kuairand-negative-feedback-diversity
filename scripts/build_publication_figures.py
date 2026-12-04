"""Build upgraded Figures 1-4 (vector PDFs + PLOS ONE 300-dpi LZW TIFFs)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import fitz
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.lines import Line2D
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "figures" / "tikz"
VEC_DIR = ROOT / "figures" / "pdf"
UPLOAD_DIR = ROOT / "figures" / "tiff"
TABLE_DIR = ROOT / "tables"
ROUND3_JSON = ROOT / "outputs" / "review_round3" / "review_round3_analysis.json"


def build_fig2() -> Path:
    specs = pl.read_csv(TABLE_DIR / "table_review_round2_key_specs.csv")
    outcomes = pl.read_csv(TABLE_DIR / "table_review_round2_outcomes.csv")
    focal_out = outcomes.filter(pl.col("outcome") == "record_weighted").row(0, named=True)
    key_names = [
        "current_reconstructed",
        "caliper_2h",
        "caliper_6h",
        "caliper_12h",
        "caliper_24h",
        "caliper_72h",
        "caliper_24h_exact_tab",
        "caliper_24h_exact_tab_timeblock6",
        "caliper_24h_exact_tab_equal_weights",
        "caliper_24h_exact_tab_index_balanced",
        "caliper_24h_exact_tab_both_one_target",
        "nearest_clock_24h_exact_tab",
    ]
    labels = {
        "current_reconstructed": "No calendar caliper",
        "caliper_2h": "2 h caliper",
        "caliper_6h": "6 h caliper",
        "caliper_12h": "12 h caliper",
        "caliper_24h": "24 h caliper",
        "caliper_72h": "72 h caliper",
        "caliper_24h_exact_tab": "24 h + exact tab",
        "caliper_24h_exact_tab_timeblock6": "24 h + tab + 6 h block",
        "caliper_24h_exact_tab_equal_weights": "24 h + tab + equal weights",
        "caliper_24h_exact_tab_index_balanced": "24 h + tab + index balance (focal)",
        "caliper_24h_exact_tab_both_one_target": "24 h + tab + one target item",
        "nearest_clock_24h_exact_tab": "24 h + tab + nearest clock",
    }
    key = (
        specs.filter(pl.col("specification").is_in(key_names))
        .with_columns(
            pl.col("specification").replace_strict(labels).alias("clean_label"),
            pl.col("specification")
            .replace_strict({name: i for i, name in enumerate(key_names)})
            .cast(pl.Int64)
            .alias("ord"),
            # Harmonize the focal row's fixed-pair bootstrap CI with Fig 4B (10,000 draws, seed 20260805)
            pl.when(pl.col("specification") == "caliper_24h_exact_tab_index_balanced")
            .then(pl.lit(float(focal_out["ci95_low"])))
            .otherwise(pl.col("ci95_low"))
            .alias("ci95_low"),
            pl.when(pl.col("specification") == "caliper_24h_exact_tab_index_balanced")
            .then(pl.lit(float(focal_out["ci95_high"])))
            .otherwise(pl.col("ci95_high"))
            .alias("ci95_high"),
        )
        .sort("ord")
    )

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#4A5568",
            "axes.linewidth": 0.75,
        }
    )

    fig, ax = plt.subplots(figsize=(7.35, 5.15))
    y = np.arange(key.height)[::-1]
    spec_list = key["specification"].to_list()
    est = key["estimate"].to_numpy()
    lo = key["ci95_low"].to_numpy()
    hi = key["ci95_high"].to_numpy()
    users = key["users"].to_list()
    clean_labels = key["clean_label"].to_list()

    # Subtle highlight bands for focal and nearest-clock rows
    for idx, sp in enumerate(spec_list):
        if sp == "caliper_24h_exact_tab_index_balanced":
            ax.axhspan(y[idx] - 0.42, y[idx] + 0.42, color="#E6F5F2", zorder=0)
        elif sp == "nearest_clock_24h_exact_tab":
            ax.axhspan(y[idx] - 0.42, y[idx] + 0.42, color="#FDECE7", zorder=0)

    # Subtle group dividers between caliper-only, same-tab covariate-matched, and nearest clock
    ax.axhline(5.5, color="#CBD5E1", linewidth=0.7, linestyle=":", zorder=1)
    ax.axhline(0.5, color="#CBD5E1", linewidth=0.7, linestyle=":", zorder=1)
    ax.axvline(0.0, color="#1F2937", linewidth=0.9, linestyle="--", zorder=1)

    for idx, sp in enumerate(spec_list):
        if sp == "caliper_24h_exact_tab_index_balanced":
            color, marker, ms, lw = "#0F766E", "D", 5.5, 1.85
        elif sp == "nearest_clock_24h_exact_tab":
            color, marker, ms, lw = "#C0392B", "^", 6.0, 1.85
        else:
            color, marker, ms, lw = "#2A6F97", "o", 4.8, 1.35

        ax.errorbar(
            est[idx],
            y[idx],
            xerr=[[est[idx] - lo[idx]], [hi[idx] - est[idx]]],
            fmt=marker,
            color=color,
            ecolor=color,
            elinewidth=lw,
            capsize=2.4,
            capthick=lw * 0.75,
            markersize=ms,
            zorder=3,
        )

    ax.set_xlim(-0.074, 0.025)
    ax.set_xticks([-0.06, -0.04, -0.02, 0.00, 0.02])
    ax.set_yticks(y, [f"{lab} (n={n})" for lab, n in zip(clean_labels, users)])
    for tick_label, sp in zip(ax.get_yticklabels(), spec_list):
        if sp == "caliper_24h_exact_tab_index_balanced":
            tick_label.set_fontweight("bold")
            tick_label.set_color("#0F5A54")
        elif sp == "nearest_clock_24h_exact_tab":
            tick_label.set_fontweight("bold")
            tick_label.set_color("#9B2C2C")
        else:
            tick_label.set_color("#1E293B")

    ax.set_ylim(-0.65, key.height - 0.35)
    ax.grid(axis="x", color="#E2E8F0", linewidth=0.6, zorder=0)
    ax.set_xlabel(
        "Paired change in target-category share (negative = lower share after feedback)",
        fontsize=8.0,
        labelpad=6,
    )

    # Right-side exact Estimate [95% CI] column
    ax.text(
        1.03,
        1.015,
        "Estimate [95% CI]",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.8,
        fontweight="bold",
        color="#17324D",
        clip_on=False,
    )
    for idx, sp in enumerate(spec_list):
        txt = f"{est[idx]:+.4f} [{lo[idx]:+.4f}, {hi[idx]:+.4f}]"
        weight = "bold" if sp in ("caliper_24h_exact_tab_index_balanced", "nearest_clock_24h_exact_tab") else "normal"
        col = "#0F5A54" if sp == "caliper_24h_exact_tab_index_balanced" else ("#9B2C2C" if sp == "nearest_clock_24h_exact_tab" else "#334155")
        ax.text(
            0.0285,
            y[idx],
            txt,
            ha="left",
            va="center",
            fontsize=6.9,
            fontweight=weight,
            color=col,
            family="DejaVu Sans Mono",
            clip_on=False,
        )

    handles = [
        Line2D([0], [0], color="#0F766E", marker="D", markersize=5.4, linewidth=1.7, label="Focal covariate-matched rule"),
        Line2D([0], [0], color="#2A6F97", marker="o", markersize=4.6, linewidth=1.35, label="Alternative covariate-matched rules"),
        Line2D([0], [0], color="#C0392B", marker="^", markersize=5.6, linewidth=1.7, label="Nearest-clock control (unmatched)"),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.02, 0.99),
        ncol=2,
        frameon=False,
        fontsize=7.5,
        handlelength=1.8,
        columnspacing=1.2,
        labelspacing=0.35,
    )

    ax.tick_params(axis="y", labelsize=7.7)
    ax.tick_params(axis="x", labelsize=7.7)
    fig.subplots_adjust(left=0.405, right=0.705, top=0.845, bottom=0.12)
    out_pdf = VEC_DIR / "Fig2.pdf"
    fig.savefig(out_pdf)
    plt.close(fig)
    return out_pdf


def build_fig3_tikz_and_compile() -> Path:
    data = json.loads(ROUND3_JSON.read_text(encoding="utf-8"))
    div = {row["outcome"]: row for row in data["diversity"]}

    def map_x(val: float, vmin: float, vmax: float, x0: float = 6.15, x1: float = 13.35) -> float:
        return x0 + (val - vmin) / (vmax - vmin) * (x1 - x0)

    def fmt_ci(row: dict, dec: int = 4) -> str:
        e, lo, hi = row["estimate"], row["ci95_low"], row["ci95_high"]
        return f"{e:+.{dec}f} [{lo:+.{dec}f}, {hi:+.{dec}f}]"

    # Panel A: Entropy [-0.05, 0.13]
    a_min, a_max = -0.05, 0.135
    ax0 = map_x(0.0, a_min, a_max)
    a_ticks = [(-0.05, "-0.05"), (0.0, "0"), (0.05, "0.05"), (0.10, "0.10")]
    a_cat = div["fixed20valid_cat50_entropy"]
    a_cre = div["fixed20valid_author_entropy"]

    # Panel B: Richness [-0.15, 1.08]
    b_min, b_max = -0.15, 1.08
    bx0 = map_x(0.0, b_min, b_max)
    b_ticks = [(0.0, "0"), (0.5, "0.5"), (1.0, "1.0")]
    b_cat_f = div["fixed20valid_cat50_richness"]
    b_cre_f = div["fixed20valid_author_richness"]
    b_cat_r = div["category_rarefied20"]
    b_cre_r = div["creator_rarefied20"]

    # Panel C: HHI [-0.032, 0.004]
    c_min, c_max = -0.032, 0.004
    cx0 = map_x(0.0, c_min, c_max)
    c_ticks = [(-0.03, "-0.03"), (-0.02, "-0.02"), (-0.01, "-0.01"), (0.0, "0")]
    c_cat = div["fixed20valid_cat50_hhi"]
    c_cre = div["fixed20valid_author_hhi"]

    lines = [
        r"\documentclass[tikz,border=4pt]{standalone}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{helvet}",
        r"\renewcommand{\familydefault}{\sfdefault}",
        r"\usetikzlibrary{arrows.meta,calc,shapes.geometric}",
        r"\definecolor{navy}{HTML}{17324D}",
        r"\definecolor{blue}{HTML}{2A6F97}",
        r"\definecolor{teal}{HTML}{0F766E}",
        r"\definecolor{coral}{HTML}{C0392B}",
        r"\definecolor{amber}{HTML}{C98A1C}",
        r"\definecolor{ink}{HTML}{1E293B}",
        r"\definecolor{muted}{HTML}{526C82}",
        r"\definecolor{grid}{HTML}{D9E2EC}",
        r"\definecolor{softteal}{HTML}{E6F5F2}",
        r"\tikzset{",
        r"  card/.style={rounded corners=4pt,draw=grid,fill=white,line width=.65pt},",
        r"  cipt/.style={line width=1.25pt},",
        r"  rowlabel/.style={anchor=east,font=\fontsize{7.1}{8.0}\selectfont,text=ink,align=right},",
        r"  rowlabelbold/.style={anchor=east,font=\bfseries\fontsize{7.1}{8.0}\selectfont,text=teal!90!black,align=right},",
        r"  numlabel/.style={anchor=west,font=\fontsize{6.8}{7.6}\selectfont\ttfamily,text=ink},",
        r"  numlabelbold/.style={anchor=west,font=\bfseries\fontsize{6.8}{7.6}\selectfont\ttfamily,text=teal!90!black},",
        r"  ticklabel/.style={font=\fontsize{6.5}{7.3}\selectfont,text=muted},",
        r"  ptitle/.style={anchor=west,font=\bfseries\fontsize{8.5}{9.5}\selectfont,text=navy},",
        r"}",
        r"\newcommand{\cidiamond}[5]{%",
        r"  \draw[cipt,draw=#5] (#2,#1)--(#4,#1);",
        r"  \draw[draw=#5,line width=.8pt] (#2,#1-0.09)--(#2,#1+0.09);",
        r"  \draw[draw=#5,line width=.8pt] (#4,#1-0.09)--(#4,#1+0.09);",
        r"  \node[diamond,fill=#5,inner sep=1.7pt] at (#3,#1) {};",
        r"}",
        r"\newcommand{\cicircle}[5]{%",
        r"  \draw[cipt,draw=#5] (#2,#1)--(#4,#1);",
        r"  \draw[draw=#5,line width=.8pt] (#2,#1-0.09)--(#2,#1+0.09);",
        r"  \draw[draw=#5,line width=.8pt] (#4,#1-0.09)--(#4,#1+0.09);",
        r"  \fill[#5] (#3,#1) circle (2.2pt);",
        r"}",
        r"\newcommand{\cisquare}[5]{%",
        r"  \draw[cipt,draw=#5] (#2,#1)--(#4,#1);",
        r"  \draw[draw=#5,line width=.8pt] (#2,#1-0.09)--(#2,#1+0.09);",
        r"  \draw[draw=#5,line width=.8pt] (#4,#1-0.09)--(#4,#1+0.09);",
        r"  \fill[#5] (#3-0.075,#1-0.075) rectangle (#3+0.075,#1+0.075);",
        r"}",
        r"\begin{document}",
        r"\begin{tikzpicture}[x=1cm,y=1cm]",
        r"  \path[use as bounding box] (0,0) rectangle (18.4,10.75);",
        "",
        r"  % Column header for numeric values",
        r"  \node[anchor=west,font=\bfseries\fontsize{7.4}{8.2}\selectfont,text=navy] at (13.68,10.48) {Estimate [95\% CI]};",
        "",
        r"  % Panel A: Entropy",
        r"  \draw[card] (0.15,7.62) rectangle (18.25,10.22);",
        r"  \node[fill=navy,text=white,rounded corners=2pt,font=\bfseries\fontsize{7.5}{8.5}\selectfont,minimum width=5.2mm,minimum height=5.2mm] at (0.55,9.82) {A};",
        r"  \node[ptitle] at (0.95,9.82) {Entropy change};",
        r"  \node[anchor=east,font=\fontsize{6.6}{7.5}\selectfont,text=muted] at (13.35,9.82) {higher = broader distribution};",
        r"  \fill[softteal] (0.28,8.78) rectangle (18.12,9.34);",
        r"  \node[rowlabelbold] at (5.85,9.06) {Category, fixed 20 valid ($n=167$)};",
        r"  \node[rowlabel] at (5.85,8.30) {Creator, fixed 20 valid ($n=167$)};",
        f"  \\node[numlabelbold] at (13.68,9.06) {{{fmt_ci(a_cat, 4)}}};",
        f"  \\node[numlabel] at (13.68,8.30) {{{fmt_ci(a_cre, 4)}}};",
    ]
    for v, lab in a_ticks:
        xp = map_x(v, a_min, a_max)
        lines.append(f"  \\draw[grid,line width=.5pt] ({xp:.3f},7.95)--({xp:.3f},9.42);")
        lines.append(f"  \\node[ticklabel,anchor=north] at ({xp:.3f},7.92) {{{lab}}};")
    lines.append(f"  \\draw[coral,dashed,line width=.85pt] ({ax0:.3f},7.95)--({ax0:.3f},9.42);")
    lines.append(
        f"  \\cidiamond{{9.06}}{{{map_x(a_cat['ci95_low'], a_min, a_max):.3f}}}{{{map_x(a_cat['estimate'], a_min, a_max):.3f}}}{{{map_x(a_cat['ci95_high'], a_min, a_max):.3f}}}{{teal}}"
    )
    lines.append(
        f"  \\cicircle{{8.30}}{{{map_x(a_cre['ci95_low'], a_min, a_max):.3f}}}{{{map_x(a_cre['estimate'], a_min, a_max):.3f}}}{{{map_x(a_cre['ci95_high'], a_min, a_max):.3f}}}{{blue}}"
    )

    # Panel B: Richness
    lines.extend(
        [
            "",
            r"  % Panel B: Richness",
            r"  \draw[card] (0.15,3.58) rectangle (18.25,7.38);",
            r"  \node[fill=navy,text=white,rounded corners=2pt,font=\bfseries\fontsize{7.5}{8.5}\selectfont,minimum width=5.2mm,minimum height=5.2mm] at (0.55,6.98) {B};",
            r"  \node[ptitle] at (0.95,6.98) {Richness change};",
            r"  \node[anchor=east,font=\fontsize{6.6}{7.5}\selectfont,text=muted] at (13.35,6.98) {higher = more distinct identifiers};",
            r"  \fill[softteal] (0.28,6.01) rectangle (18.12,6.55);",
            r"  \node[rowlabelbold] at (5.85,6.28) {Category, fixed 20 valid ($n=167$)};",
            r"  \node[rowlabel] at (5.85,5.60) {Creator, fixed 20 valid ($n=167$)};",
            r"  \node[rowlabel] at (5.85,4.92) {Category, rarefied to 20 ($n=127$)};",
            r"  \node[rowlabel] at (5.85,4.24) {Creator, rarefied to 20 ($n=129$)};",
            f"  \\node[numlabelbold] at (13.68,6.28) {{{fmt_ci(b_cat_f, 3)}}};",
            f"  \\node[numlabel] at (13.68,5.60) {{{fmt_ci(b_cre_f, 3)}}};",
            f"  \\node[numlabel] at (13.68,4.92) {{{fmt_ci(b_cat_r, 3)}}};",
            f"  \\node[numlabel] at (13.68,4.24) {{{fmt_ci(b_cre_r, 4)}}};",
        ]
    )
    for v, lab in b_ticks:
        xp = map_x(v, b_min, b_max)
        lines.append(f"  \\draw[grid,line width=.5pt] ({xp:.3f},3.92)--({xp:.3f},6.60);")
        lines.append(f"  \\node[ticklabel,anchor=north] at ({xp:.3f},3.89) {{{lab}}};")
    lines.append(f"  \\draw[coral,dashed,line width=.85pt] ({bx0:.3f},3.92)--({bx0:.3f},6.60);")
    lines.append(
        f"  \\cidiamond{{6.28}}{{{map_x(b_cat_f['ci95_low'], b_min, b_max):.3f}}}{{{map_x(b_cat_f['estimate'], b_min, b_max):.3f}}}{{{map_x(b_cat_f['ci95_high'], b_min, b_max):.3f}}}{{teal}}"
    )
    lines.append(
        f"  \\cicircle{{5.60}}{{{map_x(b_cre_f['ci95_low'], b_min, b_max):.3f}}}{{{map_x(b_cre_f['estimate'], b_min, b_max):.3f}}}{{{map_x(b_cre_f['ci95_high'], b_min, b_max):.3f}}}{{blue}}"
    )
    lines.append(
        f"  \\cisquare{{4.92}}{{{map_x(b_cat_r['ci95_low'], b_min, b_max):.3f}}}{{{map_x(b_cat_r['estimate'], b_min, b_max):.3f}}}{{{map_x(b_cat_r['ci95_high'], b_min, b_max):.3f}}}{{amber}}"
    )
    lines.append(
        f"  \\cicircle{{4.24}}{{{map_x(b_cre_r['ci95_low'], b_min, b_max):.3f}}}{{{map_x(b_cre_r['estimate'], b_min, b_max):.3f}}}{{{map_x(b_cre_r['ci95_high'], b_min, b_max):.3f}}}{{blue}}"
    )

    # Panel C: Concentration (HHI)
    lines.extend(
        [
            "",
            r"  % Panel C: HHI",
            r"  \draw[card] (0.15,0.74) rectangle (18.25,3.34);",
            r"  \node[fill=navy,text=white,rounded corners=2pt,font=\bfseries\fontsize{7.5}{8.5}\selectfont,minimum width=5.2mm,minimum height=5.2mm] at (0.55,2.94) {C};",
            r"  \node[ptitle] at (0.95,2.94) {Concentration (HHI) change};",
            r"  \node[anchor=east,font=\fontsize{6.6}{7.5}\selectfont,text=muted] at (13.35,2.94) {lower = broader distribution};",
            r"  \fill[softteal] (0.28,1.90) rectangle (18.12,2.46);",
            r"  \node[rowlabelbold] at (5.85,2.18) {Category, fixed 20 valid ($n=167$)};",
            r"  \node[rowlabel] at (5.85,1.42) {Creator, fixed 20 valid ($n=167$)};",
            f"  \\node[numlabelbold] at (13.68,2.18) {{{fmt_ci(c_cat, 4)}}};",
            f"  \\node[numlabel] at (13.68,1.42) {{{fmt_ci(c_cre, 5)}}};",
        ]
    )
    for v, lab in c_ticks:
        xp = map_x(v, c_min, c_max)
        lines.append(f"  \\draw[grid,line width=.5pt] ({xp:.3f},1.07)--({xp:.3f},2.52);")
        lines.append(f"  \\node[ticklabel,anchor=north] at ({xp:.3f},1.04) {{{lab}}};")
    lines.append(f"  \\draw[coral,dashed,line width=.85pt] ({cx0:.3f},1.07)--({cx0:.3f},2.52);")
    lines.append(
        f"  \\cidiamond{{2.18}}{{{map_x(c_cat['ci95_low'], c_min, c_max):.3f}}}{{{map_x(c_cat['estimate'], c_min, c_max):.3f}}}{{{map_x(c_cat['ci95_high'], c_min, c_max):.3f}}}{{teal}}"
    )
    lines.append(
        f"  \\cicircle{{1.42}}{{{map_x(c_cre['ci95_low'], c_min, c_max):.3f}}}{{{map_x(c_cre['estimate'], c_min, c_max):.3f}}}{{{map_x(c_cre['ci95_high'], c_min, c_max):.3f}}}{{blue}}"
    )

    # Bottom clean legend
    lines.extend(
        [
            "",
            r"  % Legend",
            r"  \node[diamond,fill=teal,inner sep=1.7pt] at (0.60,0.32) {};",
            r"  \node[anchor=west,font=\fontsize{6.6}{7.4}\selectfont,text=ink] at (0.85,0.32) {Fixed-20 category (95\% CI excludes 0)};",
            r"  \fill[amber] (6.12,0.25) rectangle (6.27,0.40);",
            r"  \node[anchor=west,font=\fontsize{6.6}{7.4}\selectfont,text=ink] at (6.42,0.32) {Rarefied-20 category (CI spans 0)};",
            r"  \fill[blue] (10.90,0.32) circle (2.2pt);",
            r"  \node[anchor=west,font=\fontsize{6.6}{7.4}\selectfont,text=ink] at (11.12,0.32) {Creator diversity (all CIs span 0)};",
            r"  \draw[coral,dashed,line width=.85pt] (15.40,0.32)--(16.00,0.32);",
            r"  \node[anchor=west,font=\fontsize{6.6}{7.4}\selectfont,text=ink] at (16.12,0.32) {Zero change};",
            r"\end{tikzpicture}",
            r"\end{document}",
        ]
    )

    tex_path = SRC_DIR / "figure3_diversity_profile_tikz.tex"
    tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return compile_tikz(tex_path, VEC_DIR / "Fig3.pdf")


def build_fig4() -> Path:
    trajectory = pl.read_csv(TABLE_DIR / "table_review_round2_event_time.csv")
    outcomes = pl.read_csv(TABLE_DIR / "table_review_round2_outcomes.csv")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#4A5568",
            "axes.linewidth": 0.75,
        }
    )

    fig = plt.figure(figsize=(7.35, 6.25))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.40)

    # Panel A: Batch-level diagnostic trajectory with broken line across excluded index batch 0
    ax1 = fig.add_subplot(gs[0])
    pre = trajectory.filter(pl.col("lag") < 0).sort("lag")
    post = trajectory.filter(pl.col("lag") > 0).sort("lag")

    ax1.axvspan(-0.48, 0.48, color="#E2E8F0", alpha=0.85, zorder=0)
    ax1.axhline(0.0, color="#1F2937", linewidth=0.85, linestyle="--", zorder=1)
    ax1.grid(axis="y", color="#E2E8F0", linewidth=0.6, zorder=0)

    ax1.errorbar(
        pre["lag"].to_numpy(),
        pre["estimate"].to_numpy(),
        yerr=np.vstack(
            [
                pre["estimate"].to_numpy() - pre["ci95_low"].to_numpy(),
                pre["ci95_high"].to_numpy() - pre["estimate"].to_numpy(),
            ]
        ),
        fmt="o-",
        color="#2A6F97",
        ecolor="#2A6F97",
        linewidth=1.35,
        markersize=4.6,
        capsize=2.4,
        label="Pre-event batches (-10 to -1)",
        zorder=3,
    )
    ax1.errorbar(
        post["lag"].to_numpy(),
        post["estimate"].to_numpy(),
        yerr=np.vstack(
            [
                post["estimate"].to_numpy() - post["ci95_low"].to_numpy(),
                post["ci95_high"].to_numpy() - post["estimate"].to_numpy(),
            ]
        ),
        fmt="s-",
        color="#0F766E",
        ecolor="#0F766E",
        linewidth=1.55,
        markersize=4.8,
        capsize=2.4,
        label="Post-event batches (+1 to +5)",
        zorder=3,
    )

    ax1.text(
        0.0,
        0.068,
        "Excluded\nindex (0)",
        ha="center",
        va="top",
        fontsize=6.9,
        fontweight="bold",
        color="#475569",
    )
    ax1.set_xlim(-10.6, 5.6)
    ax1.set_ylim(-0.076, 0.084)
    ax1.set_xticks([-10, -8, -6, -4, -2, -1, 1, 2, 3, 4, 5])
    ax1.set_xticklabels(["-10", "-8", "-6", "-4", "-2", "-1", "+1", "+2", "+3", "+4", "+5"])
    ax1.set_xlabel("Batch relative to excluded index batch (0)", fontsize=8.2, labelpad=4)
    ax1.set_ylabel("Event minus control\ncategory share", fontsize=8.2)
    ax1.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.01),
        ncol=2,
        frameon=False,
        fontsize=7.5,
        columnspacing=1.0,
    )

    # Panel B: Outcome-definition sensitivity
    ax2 = fig.add_subplot(gs[1])
    wanted = [
        "record_weighted",
        "equal_batch_weighted",
        "fixed_20_records",
        "fixed_30_records",
        "truncated_before_repeat",
        "no_repeat_record_weighted",
    ]
    out_labels = {
        "record_weighted": "Record-weighted (focal)",
        "equal_batch_weighted": "Equal batch-weighted",
        "fixed_20_records": "Fixed 20 records",
        "fixed_30_records": "Fixed 30 records",
        "truncated_before_repeat": "Truncated before repeat",
        "no_repeat_record_weighted": "No repeat feedback",
    }
    subset = (
        outcomes.filter(pl.col("outcome").is_in(wanted))
        .with_columns(
            pl.col("outcome")
            .replace_strict({name: i for i, name in enumerate(wanted)})
            .cast(pl.Int64)
            .alias("ord")
        )
        .sort("ord")
    )

    y = np.arange(subset.height)[::-1]
    names = subset["outcome"].to_list()
    ns = subset["n"].to_list()
    est = subset["estimate"].to_numpy()
    lo = subset["ci95_low"].to_numpy()
    hi = subset["ci95_high"].to_numpy()

    ax2.axhspan(y[0] - 0.42, y[0] + 0.42, color="#E6F5F2", zorder=0)
    ax2.axvline(0.0, color="#1F2937", linewidth=0.85, linestyle="--", zorder=1)
    ax2.grid(axis="x", color="#E2E8F0", linewidth=0.6, zorder=0)

    for idx, name in enumerate(names):
        is_focal = name == "record_weighted"
        color = "#0F766E" if is_focal else "#2D6A4F"
        marker = "D" if is_focal else "o"
        ms = 5.4 if is_focal else 4.7
        lw = 1.85 if is_focal else 1.4
        ax2.errorbar(
            est[idx],
            y[idx],
            xerr=[[est[idx] - lo[idx]], [hi[idx] - est[idx]]],
            fmt=marker,
            color=color,
            ecolor=color,
            elinewidth=lw,
            capsize=2.4,
            capthick=lw * 0.75,
            markersize=ms,
            zorder=3,
        )

    ax2.set_xlim(-0.052, 0.005)
    ax2.set_xticks([-0.05, -0.04, -0.03, -0.02, -0.01, 0.00])
    ax2.set_yticks(y, [f"{out_labels[name]} (n={n})" for name, n in zip(names, ns)])
    ax2.tick_params(axis="y", labelsize=7.9)
    ax2.tick_params(axis="x", labelsize=7.9)
    for tick_label, name in zip(ax2.get_yticklabels(), names):
        if name == "record_weighted":
            tick_label.set_fontweight("bold")
            tick_label.set_color("#0F5A54")
        else:
            tick_label.set_color("#1E293B")
    ax2.set_ylim(-0.65, subset.height - 0.35)
    ax2.set_xlabel("Paired change in target-category share (event minus control)", fontsize=8.2, labelpad=4)

    ax2.text(
        0.007,
        subset.height - 0.25,
        "Estimate [95% CI]",
        ha="left",
        va="bottom",
        fontsize=7.7,
        fontweight="bold",
        color="#17324D",
        clip_on=False,
    )
    for idx, name in enumerate(names):
        txt = f"{est[idx]:+.4f} [{lo[idx]:+.4f}, {hi[idx]:+.4f}]"
        is_focal = name == "record_weighted"
        ax2.text(
            0.007,
            y[idx],
            txt,
            ha="left",
            va="center",
            fontsize=6.9,
            fontweight="bold" if is_focal else "normal",
            color="#0F5A54" if is_focal else "#334155",
            family="DejaVu Sans Mono",
            clip_on=False,
        )

    # Consistent left-aligned figure panel headers with generous spacing
    ax1.set_position([0.13, 0.565, 0.835, 0.345])
    ax2.set_position([0.335, 0.085, 0.365, 0.335])
    fig.text(0.025, 0.945, "A. Batch-level diagnostic trajectory", fontsize=9.3, fontweight="bold", color="#17324D", va="top")
    fig.text(0.025, 0.468, "B. Local-avoidance outcome-definition sensitivity", fontsize=9.3, fontweight="bold", color="#17324D", va="top")

    out_pdf = VEC_DIR / "Fig4.pdf"
    fig.savefig(out_pdf)
    plt.close(fig)
    return out_pdf


def compile_tikz(tex_path: Path, dest_pdf: Path) -> Path:
    pdflatex = shutil.which("pdflatex")
    if not pdflatex:
        raise RuntimeError("pdflatex not found on PATH")
    subprocess.run(
        [
            pdflatex,
            "-interaction=nonstopmode",
            "-halt-on-error",
            f"-output-directory={SRC_DIR.as_posix()}",
            tex_path.as_posix(),
        ],
        cwd=SRC_DIR,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    compiled = SRC_DIR / f"{tex_path.stem}.pdf"
    shutil.copy2(compiled, dest_pdf)
    for ext in (".aux", ".log"):
        tmp = SRC_DIR / f"{tex_path.stem}{ext}"
        if tmp.exists():
            tmp.unlink()
    return dest_pdf


def export_plos_tiff(pdf_path: Path, tif_path: Path, dpi: int = 300) -> dict:
    doc = fitz.open(pdf_path)
    page = doc[0]
    rect = page.rect
    width_in = rect.width / 72.0
    height_in = rect.height / 72.0
    # Ensure strictly <= 7.5 in wide and <= 8.75 in high
    scale = 1.0
    if width_in > 7.45:
        scale = min(scale, 7.45 / width_in)
    if height_in * scale > 8.70:
        scale = min(scale, 8.70 / height_in)
    zoom = (dpi / 72.0) * scale
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), colorspace=fitz.csRGB, alpha=False)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    tif_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(tif_path, format="TIFF", compression="tiff_lzw", dpi=(dpi, dpi))
    size_mb = tif_path.stat().st_size / (1024 * 1024)
    phys_w = pix.width / dpi
    phys_h = pix.height / dpi
    assert 2.63 <= phys_w <= 7.50, f"{tif_path.name} width {phys_w:.2f} in out of PLOS bounds"
    assert phys_h <= 8.75, f"{tif_path.name} height {phys_h:.2f} in exceeds PLOS 8.75 in limit"
    assert size_mb <= 10.0, f"{tif_path.name} size {size_mb:.2f} MB exceeds PLOS 10 MB limit"
    return {
        "file": tif_path.name,
        "pixels": f"{pix.width}x{pix.height}",
        "inches": f"{phys_w:.2f}x{phys_h:.2f}",
        "dpi": dpi,
        "mode": img.mode,
        "compression": "tiff_lzw",
        "size_mb": round(size_mb, 3),
    }


def main() -> None:
    VEC_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    pdfs = [
        compile_tikz(SRC_DIR / "figure1_design_overview_tikz.tex", VEC_DIR / "Fig1.pdf"),
        build_fig2(),
        build_fig3_tikz_and_compile(),
        build_fig4(),
    ]

    summary = []
    for i, pdf_path in enumerate(pdfs, start=1):
        tif_path = UPLOAD_DIR / f"Fig{i}.tif"
        info = export_plos_tiff(pdf_path, tif_path, dpi=300)
        summary.append(info)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
