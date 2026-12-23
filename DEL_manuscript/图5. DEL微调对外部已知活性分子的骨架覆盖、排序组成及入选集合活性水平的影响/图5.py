#!/usr/bin/env python3
"""Native-vector seven-panel composite with extra vertical room for panel G."""

import hashlib
import json
from pathlib import Path
import shutil
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator, PercentFormatter
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
sys.path.append(str(OUT.parents[1]/"public_data_control/all_targets_deepcoyft_top1_active_hit_overlap_novelty/activity_rank_reshaping"))
from plot_activity_rank_reshaping import TARGETS, MODELS, LABELS, BLUE, GREEN, ORANGE, GRAY

STEM = "DEL_FT_scaffold_expansion_rank_reshaping_and_potency_ABCDEFG"
WIDTH_MM, HEIGHT_MM = 183, 300
G_HEIGHT_MM = 22
G_ROW_TOPS_MM = [212, 240, 268]
TARGET_COLORS = dict(zip(TARGETS, ["#2D7192", "#AE603F", "#377F6B", "#89639A", "#A38628", "#4C67A1", "#A4466B", "#557E80", "#705644"]))
MARKERS = dict(zip(MODELS, ["o", "s", "^", "D", "v", "P", "X"]))
DISPLAY = dict(zip(TARGETS, LABELS))
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"],
                     "font.size": 6, "axes.labelsize": 6, "axes.titlesize": 7,
                     "xtick.labelsize": 5.5, "ytick.labelsize": 6, "legend.fontsize": 5.5,
                     "svg.fonttype": "none", "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": .55, "xtick.major.width": .55, "ytick.major.width": .55,
                     "xtick.major.size": 2.2, "ytick.major.size": 2.2})


def axes_mm(fig, x, top, width, height):
    return fig.add_axes([x/WIDTH_MM, 1-(top+height)/HEIGHT_MM, width/WIDTH_MM, height/HEIGHT_MM])


def title(fig, letter, text, x, top):
    fig.text((x-13)/WIDTH_MM, 1-top/HEIGHT_MM, letter, fontsize=10, weight="bold", va="bottom")
    fig.text(x/WIDTH_MM, 1-top/HEIGHT_MM, text, fontsize=7, weight="bold", va="bottom")


def target_axis(ax):
    ax.set_yticks(range(9), LABELS)
    ax.set_ylim(8.6, -.6)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.grid(axis="x", color="#e2e5e7", lw=.45)
    ax.set_axisbelow(True)


def legend_region(fig, x, top, width, height, handles, columns=1):
    ax = axes_mm(fig, x, top, width, height)
    ax.set_axis_off()
    ax.legend(handles=handles, loc="upper left", ncol=columns, frameon=False,
              borderaxespad=0, borderpad=0, handletextpad=.4, labelspacing=.35,
              columnspacing=1, handlelength=1.25, fontsize=5.5)
    return ax


def draw_AB(fig, summary):
    a = axes_mm(fig, 23, 15, 62, 34)
    b = axes_mm(fig, 115, 15, 62, 34)
    title(fig, "A", "Active scaffolds in the top 1%", 23, 12)
    title(fig, "B", "Newly retrieved active molecules", 115, 12)
    for ax in [a, b]:
        target_axis(ax)
    for i, target in enumerate(TARGETS):
        sub = summary.loc[summary.target.eq(target)]
        for off, row in zip(np.linspace(-.13, .13, len(sub)), sub.itertuples()):
            a.plot([row.cold_scaffold_n, row.ft_scaffold_n], [i+off]*2, color="#b6bdc1", lw=.6, zorder=1)
            a.scatter(row.cold_scaffold_n, i+off, s=7, facecolors="white", edgecolors=BLUE, linewidths=.6, zorder=2)
            a.scatter(row.ft_scaffold_n, i+off, s=8, color=GREEN, linewidths=0, zorder=3)
        a.scatter(sub.cold_scaffold_n.mean(), i-.22, marker="D", s=18, color=BLUE, zorder=4)
        a.scatter(sub.ft_scaffold_n.mean(), i+.22, marker="D", s=18, color=GREEN, zorder=4)
        pieces = [sub.gained_active_old_scaffold_n.mean(),
                  (sub.gained_active_new_scaffold_n-sub.gained_active_new_scaffold_absent_DEL_n).mean(),
                  sub.gained_active_new_scaffold_absent_DEL_n.mean(), sub.gained_active_no_scaffold_n.mean()]
        assert np.isclose(sum(pieces), sub.gained_active_n.mean())
        left = 0
        for value, color, hatch in zip(pieces, [GRAY, BLUE, GREEN, "#d5d8da"], [None, None, None, "///"]):
            b.barh(i, value, left=left, height=.66, color=color, edgecolor="white", lw=.25, hatch=hatch)
            left += value
    a.set_xlim(left=0)
    b.set_xlim(left=0)
    a.set_xlabel("Unique scaffolds per model", labelpad=3)
    b.set_xlabel("Gained active molecules per model (mean)", labelpad=3)
    legend_region(fig, 23, 58, 62, 8, [
        Line2D([], [], marker="D", ls="", color=BLUE, markersize=3.5, label="Pre-FT (cold_v4)"),
        Line2D([], [], marker="D", ls="", color=GREEN, markersize=3.5, label="Deepcoy FT")], columns=2)
    legend_region(fig, 115, 58, 65, 11, [
        Patch(color=GRAY, label="Existing scaffold"), Patch(color=BLUE, label="New scaffold; in DEL pool"),
        Patch(color=GREEN, label="New scaffold; absent from DEL pool")])
    return [a, b]


def draw_CD(fig, scatter):
    c = axes_mm(fig, 23, 78, 62, 31)
    d = axes_mm(fig, 115, 78, 62, 31)
    title(fig, "C", "vs Original pretrain", 23, 75)
    title(fig, "D", "vs Cold-v4 pretrain", 115, 75)
    audits = []
    positive = scatter.loc[scatter.plotted]
    assert positive.gained_active_n.gt(0).all()
    ymin = max(0, np.floor(positive.new_scaffold_fraction.min()*10)/10-.03)
    for ax, baseline in [(c, "Original pretrain"), (d, "cold_v4")]:
        rows = scatter.loc[scatter.baseline.eq(baseline)]
        for row in rows.loc[rows.plotted].itertuples():
            ax.scatter(row.gained_active_n, row.new_scaffold_fraction, s=16,
                       color=TARGET_COLORS[row.target], marker=MARKERS[row.model],
                       edgecolors="white", linewidths=.35, zorder=3)
        ax.set_xscale("log")
        ax.set_xlim(.75, 1050)
        ax.set_xticks([1, 3, 10, 30, 100, 300, 1000], ["1", "3", "10", "30", "100", "300", "1000"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_ylim(ymin, 1.07)
        ax.set_yticks(np.arange(np.ceil(ymin*5)/5, 1.01, .2))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.grid(axis="y", color="#e2e5e7", lw=.45)
        ax.set_xlabel("Gained active molecules (log scale)", labelpad=3)
        ax.set_ylabel("Gained actives with new scaffolds", labelpad=4)
        audits.append({"panel": "C" if ax is c else "D", "baseline": baseline,
                       "source_rows": len(rows), "plotted": int(rows.plotted.sum()),
                       "zero_gain_rows": rows.loc[~rows.plotted, ["target", "model"]].to_dict("records")})
    target_handles = [Line2D([], [], marker="o", ls="", color=TARGET_COLORS[t], markersize=3.5, label=DISPLAY[t]) for t in TARGETS]
    model_handles = [Line2D([], [], marker=MARKERS[m], ls="", color="#505960", markersize=3.5, label=m) for m in MODELS]
    legend_region(fig, 23, 119, 67, 12, target_handles, columns=3)
    legend_region(fig, 115, 119, 65, 12, model_handles, columns=2)
    return [c, d], audits


def draw_EF(fig, summary):
    e = axes_mm(fig, 23, 144, 62, 33)
    f = axes_mm(fig, 115, 144, 62, 33)
    title(fig, "E", "Fate of pre-FT strong active hits", 23, 141)
    title(fig, "F", "Rank changes in fixed active cohorts", 115, 141)
    for ax in [e, f]:
        target_axis(ax)
    for i, target in enumerate(TARGETS):
        sub = summary.loc[summary.target.eq(target)]
        columns = ["baseline_strong_promoted_retained_n", "baseline_strong_unchanged_retained_n",
                   "baseline_strong_demoted_retained_n", "baseline_strong_lost_n"]
        counts = sub[columns].sum()
        n = sub.baseline_top1_strong_n.sum()
        assert counts.sum() == n
        left = 0
        if n:
            for value, color in zip(counts, [GREEN, GRAY, BLUE, ORANGE]):
                percent = value / n * 100
                e.barh(i, percent, left=left, height=.66, color=color, edgecolor="white", lw=.25)
                left += percent
        else:
            e.text(50, i, "NA", ha="center", va="center", fontsize=5.5)
        e.text(102, i, str(int(n)), va="center", fontsize=5.5)
        for field, off, color, marker in [
                ("all_strong_median_log2_rank_promotion", -.16, BLUE, "o"),
                ("baseline_strong_median_log2_rank_promotion", .16, ORANGE, "s")]:
            values = sub.loc[sub[field].notna(), field]
            f.scatter(values, i+off+np.linspace(-.05,.05,len(values)), s=8, color=color, marker=marker, alpha=.7, linewidths=0)
            if len(values):
                f.scatter(values.median(), i+off, s=22, color=color, marker="D", edgecolors="white", linewidths=.4, zorder=4)
    e.set_xlim(0, 114)
    e.set_xticks([0, 25, 50, 75, 100])
    e.text(102, -.95, "n", fontsize=5.5, fontstyle="italic")
    e.set_xlabel("Baseline strong-hit transitions (%)", labelpad=3)
    f.axvline(0, color="#666666", lw=.6, ls="--")
    f.set_xlabel("log2(rank before / rank after)\nPositive = promoted; negative = demoted", labelpad=3)
    legend_region(fig, 23, 187, 66, 9, [
        Patch(color=GREEN, label="Promoted, retained"), Patch(color=GRAY, label="Unchanged, retained"),
        Patch(color=BLUE, label="Demoted, retained"), Patch(color=ORANGE, label="Left top 1%")], columns=2)
    legend_region(fig, 115, 190, 65, 7, [
        Line2D([], [], marker="o", ls="", color=BLUE, markersize=3.5, label="All strong actives"),
        Line2D([], [], marker="s", ls="", color=ORANGE, markersize=3.5, label="Pre-FT top-1% strong actives")])
    return [e, f]


def draw_G(fig, potency):
    title(fig, "G", "Measured potency of top-1% active-hit sets", 23, 202)
    legend_region(fig, 101, 204, 78, 5, [
        Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=BLUE, markersize=3.5, label="Pre-FT (cold_v4)"),
        Line2D([], [], marker="o", ls="", color=GREEN, markersize=3.5, label="Deepcoy FT")], columns=2)
    valid = potency.p_from_median_IC50_Ki_nM.notna()
    assert np.isfinite(potency.loc[valid, "p_from_median_IC50_Ki_nM"]).all()
    xmin = min(5.85, potency.loc[valid, "p_from_median_IC50_Ki_nM"].min()-.10)
    xmax = max(10.15, potency.loc[valid, "p_from_median_IC50_Ki_nM"].max()+.10)
    axes = []
    audit = []
    for i, target in enumerate(TARGETS):
        col, row = i%3, i//3
        x = [28, 82, 137][col]
        top = G_ROW_TOPS_MM[row]
        ax = axes_mm(fig, x, top, 40, G_HEIGHT_MM)
        axes.append(ax)
        ax.set_title(DISPLAY[target], loc="left", fontsize=6.5, fontweight="bold", pad=2)
        records = potency.loc[potency.target.eq(target)].set_index(["model", "state"])
        for y, model in enumerate(MODELS):
            values = []
            for state in ["cold_v4", "DeepCoy FT"]:
                if (model, state) not in records.index:
                    values.append(np.nan)
                else:
                    values.append(records.loc[(model, state), "p_from_median_IC50_Ki_nM"])
            before, after = values
            if np.isfinite(before) and np.isfinite(after):
                ax.plot(values, [y,y], color="#aeb6bc", lw=.65, zorder=1)
            if np.isfinite(before):
                ax.scatter(before,y,s=13,facecolors="white",edgecolors=BLUE,linewidths=.75,zorder=2)
            if np.isfinite(after):
                ax.scatter(after,y,s=10,color=GREEN,linewidths=0,zorder=3)
            if (model, "cold_v4") not in records.index:
                ax.text(xmin+.06, y, "NA: mapping", va="center", fontsize=5, color="#5d6469")
            elif not np.isfinite(before) or not np.isfinite(after):
                absent = "Pre" if not np.isfinite(before) else "FT"
                ax.text(xmax-.06, y, f"{absent}: no hits", va="center", ha="right", fontsize=5, color="#5d6469")
        ax.set_yticks(range(7), MODELS if col==0 else [""]*7, fontsize=5.5)
        ax.tick_params(axis="y",length=0,pad=3)
        ax.set_ylim(6.65,-.65)
        ax.set_xlim(xmin,xmax)
        ax.set_xticks([6,7,8,9,10])
        if row < 2:
            ax.tick_params(axis="x",labelbottom=False)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x",color="#e2e5e7",lw=.45)
        ax.set_axisbelow(True)
        audit.append({"target":target,"source_rows":len(records),"missing_medians":int(records.p_from_median_IC50_Ki_nM.isna().sum()),"xlim":[xmin,xmax]})
    fig.text(.56,1-297/HEIGHT_MM,"pIC50 / pKi from median IC50 / Ki (higher is stronger)",ha="center",fontsize=6)
    return axes,audit


def audit_G_layout(fig, axes):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    minimum_gap_mm = float("inf")
    for ax in axes:
        labels = [label for label in ax.get_yticklabels() if label.get_text()]
        boxes = sorted((label.get_window_extent(renderer) for label in labels), key=lambda b: b.y0)
        for before, after in zip(boxes, boxes[1:]):
            assert not before.overlaps(after), "G model labels overlap"
            minimum_gap_mm = min(minimum_gap_mm, (after.y0-before.y1)/fig.dpi*25.4)
    for row in range(2):
        for col in range(3):
            upper, lower = axes[row*3+col], axes[(row+1)*3+col]
            assert upper.get_tightbbox(renderer).y0 > lower.get_tightbbox(renderer).y1, "G target rows overlap"
    return {"small_plot_height_mm": G_HEIGHT_MM, "previous_small_plot_height_mm": 12.5,
            "row_tops_mm": G_ROW_TOPS_MM, "minimum_model_label_gap_mm": minimum_gap_mm,
            "model_labels_nonoverlapping": True, "target_rows_nonoverlapping": True,
            "width_unchanged_mm": WIDTH_MM, "A_to_F_physical_geometry_unchanged": True}


def audit_canvas(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    problems=[]
    outside_view_ticks = set()
    for ax in fig.axes:
        for axis, limits in [(ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())]:
            low, high = sorted(limits)
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                # Matplotlib retains tick artists outside the view but does not render them.
                if not low <= tick.get_loc() <= high:
                    outside_view_ticks.update([id(tick.label1), id(tick.label2)])
    for text in fig.findobj(match=mpl.text.Text):
        if text.get_visible() and text.get_text() and id(text) not in outside_view_ticks:
            b=text.get_window_extent(renderer)
            if b.x0 < -.8 or b.y0 < -.8 or b.x1 > fig.bbox.width+.8 or b.y1 > fig.bbox.height+.8:
                problems.append((text.get_text(), [round(v,1) for v in b.extents]))
    if problems:
        raise ValueError(f"Text outside canvas: {problems}")


def main():
    source_paths=[OUT/name for name in ["panels_ABEF_source_data.csv", "panels_CD_source_data.csv", "panel_G_source_data.csv"]]
    source_hashes={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths}
    summary=pd.read_csv(OUT/"panels_ABEF_source_data.csv")
    scatter=pd.read_csv(OUT/"panels_CD_source_data.csv")
    potency=pd.read_csv(OUT/"panel_G_source_data.csv")
    assert len(summary)==62 and len(potency)==124
    fig=plt.figure(figsize=(7.204724,HEIGHT_MM/25.4))
    fig.text(.5,1-4/HEIGHT_MM,"DEL fine-tuning: scaffold expansion, rank reshaping and measured potency",
             ha="center",va="center",fontsize=8.5,fontweight="bold")
    ab=draw_AB(fig,summary)
    cd,cd_audit=draw_CD(fig,scatter)
    ef=draw_EF(fig,summary)
    g,g_audit=draw_G(fig,potency)
    audit_canvas(fig)
    layout_audit=audit_G_layout(fig,g)
    fig.savefig(OUT/f"{STEM}.pdf")
    fig.savefig(OUT/f"{STEM}.svg")
    fig.savefig(OUT/f"{STEM}.png",dpi=600)
    fig.savefig(OUT/f"{STEM}.tiff",dpi=600,pil_kwargs={"compression":"tiff_lzw"})
    fig.savefig(OUT/f"{STEM}_preview.png",dpi=300)
    # Keep the manuscript-facing aliases synchronized with the reproducible exports.
    for extension in ["pdf", "svg", "png", "tiff"]:
        shutil.copy2(OUT/f"{STEM}.{extension}", OUT/f"图5.{extension}")
    plt.close(fig)
    assert source_hashes=={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths}
    qa={"dimensions_mm":[WIDTH_MM,HEIGHT_MM],"backend":"Python/matplotlib", "native_vector_redraw":True,
        "matched_pairs":62,"data_sampling":False,"scientific_values":"Existing audited source values reused unchanged; legend text DEL FT changed to Deepcoy FT in A and G",
        "FT_legend_label_revision":{"old":"DEL FT","new":"Deepcoy FT","panels":["A","G"],"data_and_layout_unchanged":True},
        "legend_revision":{"removed_entry":"No ring scaffold","data_and_layout_unchanged":True},
        "panel_mapping":{"A":"new A","B":"new B","C":"old A, Original baseline recomputed","D":"old B, cold_v4 baseline recomputed",
                         "E":"new C","F":"new D","G":"old C, potency recomputed from identity-matched selections"},
        "CD":cd_audit,"G":g_audit,"text_within_canvas":True,"G_layout_revision":layout_audit,
        "source_CSV_hashes":source_hashes,"source_CSVs_unchanged_during_render":True,
        "figure_contract":"Expanded active-scaffold retrieval is evaluated alongside fixed-cohort rank reshaping and selected-set measured potency; no universal improvement claim.",
        "statistics":"Existing descriptive counts/fractions/medians, no independent new seeds or inferential uncertainty available.",
        "static_warning_review":"C/D assert positive gained-active counts before log axes; rank log2 values are inherited, not recomputed. Descriptive model summaries are not repeated-seed inference, so no new error bars are fabricated.",
        "remaining_limits":"Relative novelty only; no new wet-lab discovery. IC50/Ki pooled descriptively. Tie sensitivity is supplied by existing analysis. Height must be checked against the destination journal."}
    (OUT/"combined_figure_QA.json").write_text(json.dumps(qa,indent=2)+"\n")
    print(json.dumps(qa,indent=2))


if __name__=="__main__":
    main()
