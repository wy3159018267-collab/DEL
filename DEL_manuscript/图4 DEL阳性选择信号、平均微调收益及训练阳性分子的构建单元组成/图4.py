#!/usr/bin/env python3
"""Reproduce the signal/gain/BB composite for the seven requested targets."""

import hashlib
import itertools
import json
import shutil
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr


OUT = Path(__file__).resolve().parent
STEM = "positive_signal_index_DeepCoyFT_gain_and_training_BB_composition_combined_ABC"
BB_SOURCE = OUT.parent / "all9_targets_DEL_BB_comparison/training_positive_BB_composition/all9_targets_training_DEL_positive_most_frequent_BB_source_data.csv"
TARGETS = ["BRD4", "MAPK14", "sEH", "CAIX", "PARP2", "DDR1", "AuroraA"]
COLORS = dict(zip(TARGETS, ["#326395", "#3F8D65", "#D07927", "#BE5065", "#715B93", "#805B3D", "#506578"]))
DISPLAY = {"AuroraA": "Aurora A"}
SIGNAL_COLUMN = "positive_signal_index_mean"
ORIGINAL_HEIGHT_MM = 230
BC_GAP_REDUCTION_MM = 12
FIGURE_HEIGHT_MM = ORIGINAL_HEIGHT_MM - BC_GAP_REDUCTION_MM
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.linewidth": 0.5, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False,
    "pdf.fonttype": 42, "svg.fonttype": "none",
})


def read(suffix):
    return pd.read_csv(OUT / f"{STEM}_{suffix}.csv")


def style(ax):
    ax.tick_params(length=2.5, width=0.5, labelsize=6)
    ax.grid(color="#E8EAED", linewidth=0.5)
    ax.set_axisbelow(True)


def exact_spearman(x, y):
    if len(x) != len(y) or len(x) < 3 or not np.isfinite(np.column_stack([x, y])).all():
        raise ValueError("Exact correlation requires matched finite observations")
    xr, yr = rankdata(x), rankdata(y)
    xr, yr = xr - xr.mean(), yr - yr.mean()
    denominator = np.linalg.norm(xr) * np.linalg.norm(yr)
    if denominator <= 0:
        raise ValueError("Exact correlation requires nonconstant observations")
    observed = np.dot(xr, yr) / denominator
    null = np.array(list(itertools.permutations(yr))) @ xr / denominator
    return observed, float(np.mean(np.abs(null) >= abs(observed) - 1e-12)), len(null)


def mean_signal_statistics(association):
    rows, loo = [], []
    for column, label in [("mean_delta_AUPRC", "Mean delta AUPRC"),
                          ("mean_delta_EF1", "Mean delta EF@1%")]:
        test = "DUD-E test" if column == "mean_delta_AUPRC" else "DeepCoy test"
        x, y = association[SIGNAL_COLUMN].to_numpy(), association[column].to_numpy()
        rho, p_exact, permutations = exact_spearman(x, y)
        approximate = spearmanr(x, y)
        if not np.isclose(rho, approximate.statistic):
            raise ValueError("Exact and scipy Spearman coefficients disagree")
        rows.append({"x_metric": "Mean assay-reference-normalized DEL positive-signal index",
                     "y_metric": label, "test_set": test, "n_targets": len(x),
                     "spearman_rho": rho, "p_value_two_sided": p_exact,
                     "p_value_scipy_two_sided": approximate.pvalue,
                     "p_method": "Exact two-sided permutation; absolute Spearman rho",
                     "n_permutations": permutations,
                     "aggregation": f"Equal-weight mean across seven models on matched {test}"})
        for target in TARGETS:
            sub = association.loc[association.target.ne(target)]
            r, p, n = exact_spearman(sub[SIGNAL_COLUMN], sub[column])
            loo.append({"metric": label, "omitted_target": target, "n_targets": len(sub),
                        "spearman_rho": r, "p_exact_two_sided": p, "n_permutations": n})
    stats = pd.DataFrame(rows)
    order = np.argsort(stats.p_value_two_sided.to_numpy())
    adjusted = np.maximum.accumulate(stats.p_value_two_sided.to_numpy()[order] * np.array([2, 1]))
    stats.loc[order, "p_holm_two_endpoints"] = np.minimum(adjusted, 1)
    return stats, pd.DataFrame(loo)


def draw_gain_panel(ax, association, record, column, metric):
    x, y = association[SIGNAL_COLUMN].to_numpy(), association[column].to_numpy()
    observed = spearmanr(x, y)
    reference_p = record.get("p_value_scipy_two_sided", record.p_value_two_sided)
    if not np.allclose([observed.statistic, observed.pvalue], [record.spearman_rho, reference_p]):
        raise ValueError("B statistics do not reproduce plotted coordinates")
    slope, intercept = np.polyfit(x, y, 1)
    xx = np.linspace(-0.08, x.max() + 0.18, 100)
    ax.plot(xx, slope * xx + intercept, linewidth=1, color="#3C6F90", zorder=1)
    ax.axhline(0, color="#737D84", linewidth=0.7, linestyle="--", zorder=0)
    ax.scatter(x, y, s=32, color="#419B86", edgecolor="#174C48", linewidth=0.7, zorder=3)
    ax.set_xlim(-0.45, 5.6)
    span = np.ptp(y)
    ax.set_ylim(min(0, y.min()) - 0.12 * span, y.max() + 0.30 * span)
    ax.set_xticks(range(6))
    ax.set_title(metric, fontsize=7.5, fontweight="bold", loc="left", pad=6)
    ax.set_xlabel("Mean positive-signal index (log2)", fontsize=7)
    ax.set_ylabel(f"Mean delta {metric}\n(DeepCoy FT - cold_v4)", fontsize=7)
    method = "Exact P" if "n_permutations" in record.index else "P"
    reserved = ax.text(0.035, 0.97,
                       f"{method} = {record.p_value_two_sided:.3g}; n = 7 targets",
                       transform=ax.transAxes, fontsize=6, ha="left", va="top", color="#232B30")
    style(ax)
    return reserved


def label_gain_points(fig, ax, association, column, reserved):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    coords = ax.transData.transform(association[[SIGNAL_COLUMN, column]].to_numpy())
    points = [Bbox.from_extents(x - 5, y - 5, x + 5, y + 5) for x, y in coords]
    occupied = [reserved.get_window_extent(renderer).expanded(1.04, 1.08)]
    curves = [line.get_transform().transform(line.get_path().interpolated(120).vertices) for line in ax.lines]
    audit = []
    for row in association.itertuples(index=False):
        placed = False
        for radius in [5, 8, 11, 15, 20, 25, 30]:
            for dx, dy in [(radius, 0), (-radius, 0), (0, radius), (0, -radius),
                           (radius, radius), (-radius, radius), (radius, -radius), (-radius, -radius)]:
                text = ax.annotate(DISPLAY.get(row.target, row.target),
                                   (getattr(row, SIGNAL_COLUMN), getattr(row, column)),
                                   xytext=(dx, dy), textcoords="offset points", fontsize=6, color="#232B30",
                                   ha="left" if dx > 0 else "right" if dx < 0 else "center",
                                   va="bottom" if dy > 0 else "top" if dy < 0 else "center", zorder=5)
                box = text.get_window_extent(renderer).expanded(1.06, 1.08)
                inside = box.x0 > ax.bbox.x0 + 1 and box.x1 < ax.bbox.x1 - 1 and box.y0 > ax.bbox.y0 + 1 and box.y1 < ax.bbox.y1 - 1
                crosses = any(any(box.contains(x, y) for x, y in curve) for curve in curves)
                if inside and not crosses and not any(box.overlaps(other) for other in occupied + points):
                    occupied.append(box)
                    audit.append({"target": row.target, "offset_pt": [dx, dy]})
                    placed = True
                    break
                text.remove()
            if placed:
                break
        if not placed:
            raise ValueError(f"Cannot place gain label: {row.target}/{column}")
    return audit


def build_ab(detail, summary, association, stats):
    fig = plt.figure(figsize=(7.0, FIGURE_HEIGHT_MM / 25.4))
    offset, scale = (80 - BC_GAP_REDUCTION_MM) / FIGURE_HEIGHT_MM, 150 / FIGURE_HEIGHT_MM

    def axes(left, bottom, width, height):
        return fig.add_axes([left, offset + scale * bottom, width, scale * height])

    def text(x, y, label, **kwargs):
        return fig.text(x, offset + scale * y, label, **kwargs)

    text(0.02, 0.980, "A", fontsize=11, fontweight="bold", va="top")
    text(0.55, 0.980, "Reference-normalized positive DEL signal index", fontsize=9,
         fontweight="bold", ha="center", va="top")
    median_ax = axes(0.13, 0.655, 0.335, 0.245)
    ecdf_ax = axes(0.595, 0.655, 0.385, 0.245)
    median_ax.set_title("Mean positive signal", fontsize=7.5, fontweight="bold", loc="left", pad=6)
    ecdf_ax.set_title("Positive-signal distributions", fontsize=7.5, fontweight="bold", loc="left", pad=6)
    for i, target in enumerate(TARGETS):
        row = summary.loc[target]
        values = np.sort(detail.loc[detail.target.eq(target), "positive_signal_index"].to_numpy())
        quantiles = values if len(values) == 0 else np.quantile(values, [0.25, 0.5, 0.75])
        if len(values) != row.n_positive or not np.allclose(quantiles, row[[
                "positive_signal_index_q25", "positive_signal_index_median", "positive_signal_index_q75"]].to_numpy(float)):
            raise ValueError(f"Signal summary does not reproduce detail: {target}")
        mean = values.mean()
        if not np.isclose(mean, row[SIGNAL_COLUMN]):
            raise ValueError(f"Mean signal does not reproduce detail: {target}")
        median_ax.plot(mean, i, "o", markersize=4, color=COLORS[target])
        median_ax.text(mean + 0.13, i, f"{mean:.2f}", fontsize=6, va="center", color="#232B30")
        ecdf_ax.plot(values, np.arange(1, len(values) + 1) / len(values), color=COLORS[target], linewidth=1.1)
    for ax in [median_ax, ecdf_ax]:
        ax.axvline(0, color="#737D84", linestyle="--", linewidth=0.7)
        ax.set_xlabel("Positive-signal index (log2)", fontsize=7)
        style(ax)
    median_ax.set_xlim(-0.25, 6.15)
    median_ax.set_ylim(6.5, -0.5)
    median_ax.set_yticks(range(7), [DISPLAY.get(t, t) for t in TARGETS], fontsize=6.5)
    median_ax.set_xticks(range(6))
    median_ax.yaxis.grid(False)
    ecdf_ax.set_xlim(-0.4, 8.6)
    ecdf_ax.set_ylim(-0.03, 1.05)
    ecdf_ax.set_xticks([0, 2, 4, 6, 8])
    ecdf_ax.set_ylabel("Cumulative fraction of positives", fontsize=7)
    handles = [Line2D([], [], color=COLORS[t], linewidth=1.3,
                      label=f"{DISPLAY.get(t, t)} (n={int(summary.loc[t, 'n_positive']):,})") for t in TARGETS]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.55, offset + scale * 0.590),
               ncol=4, fontsize=6, columnspacing=1.4, handlelength=1.5, labelspacing=0.5)
    text(0.02, 0.495, "B", fontsize=11, fontweight="bold", va="top")
    text(0.55, 0.495, "DEL signal and fine-tuning gain", fontsize=9,
         fontweight="bold", ha="center", va="top")
    jobs = []
    for left, column, metric, key in [(0.11, "mean_delta_AUPRC", "AUPRC", "Mean delta AUPRC"),
                                      (0.605, "mean_delta_EF1", "EF1%", "Mean delta EF@1%")]:
        ax = axes(left, 0.155, 0.370, 0.265)
        record = stats.loc[stats.y_metric.eq(key)].iloc[0]
        reserved = draw_gain_panel(ax, association, record, column, metric)
        jobs.append((ax, column, reserved))
    fig._gain_label_audit = [label_gain_points(fig, ax, association, column, reserved) for ax, column, reserved in jobs]
    return fig


def add_c(fig, data):
    panels, labels, axes = [], [], []
    # Remove only the inter-row band; keep panel sizes and bottom margin in mm.
    scale = ORIGINAL_HEIGHT_MM / FIGURE_HEIGHT_MM
    for cycle, left in zip([1, 2, 3], [0.13, 0.43, 0.73]):
        ax = fig.add_axes([left, 0.068 * scale, 0.245, 0.220 * scale], sharey=axes[0] if axes else None)
        axes.append(ax)
        sub = data.loc[data.cycle.eq(cycle)].set_index("target").loc[TARGETS]
        ax.set_xlim(0, 100)
        ax.set_ylim(len(TARGETS) - 0.4, -0.6)
        ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_yticks(range(len(TARGETS)), [DISPLAY.get(t, t) for t in TARGETS])
        ax.tick_params(axis="x", length=2.5, pad=3, labelsize=6, color="#65727B")
        ax.tick_params(axis="y", length=0, pad=6, labelsize=6.5, labelleft=cycle == 1)
        ax.grid(axis="x", color="#E5EAED", linewidth=0.5)
        ax.hlines(range(len(TARGETS)), 0, 100, color="#EFF1F2", linewidth=0.45, zorder=0)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#65727B")
        ax.set_title(f"Cycle {cycle}", fontsize=7.5, fontweight="bold", loc="left", pad=6)
        for i, row in enumerate(sub.itertuples()):
            if not row.cycle_encoded:
                ax.text(50, i, "Not encoded", fontsize=6, color="#515C65", ha="center", va="center")
                continue
            x = row.most_frequent_BB_fraction * 100
            ax.scatter([x], [i], s=23, color="#176278", edgecolor="white", linewidth=0.6, zorder=3, clip_on=False)
            near_right = x > 85
            label = ax.annotate(f"{x:.1f}%", (x, i), xytext=(-4.5 if near_right else 4.5, 0),
                                textcoords="offset points", ha="right" if near_right else "left",
                                va="center", fontsize=6.5, color="#172C35", annotation_clip=False)
            labels.append((ax, label))
        panels.append({"cycle": cycle, "points": int(sub.cycle_encoded.sum()),
                       "unencoded": int((~sub.cycle_encoded).sum()), "target_order": TARGETS})
    fig.text(0.02, 0.340 * scale, "C", fontsize=11, fontweight="bold", va="top")
    header = fig.text(0.55, 0.340 * scale, "BB concentration in DEL training positives", fontsize=9, fontweight="bold", ha="center", va="top")
    fig.text(0.55, 0.021 * scale, "Most frequent BB among annotated positives (%)", fontsize=7, ha="center")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    b_label_bottom = min(ax.xaxis.label.get_window_extent(renderer).y0 for ax in fig.axes[2:4])
    fig._bc_gap_mm = (b_label_bottom - header.get_window_extent(renderer).y1) / fig.dpi * 25.4
    if fig._bc_gap_mm < 4:
        raise ValueError("B/C heading clearance is less than 4 mm")
    return panels, labels


def main():
    # Keep A/B's seven-target evidence; exclude only the two requested C targets.
    detail, summary, association = [read(s) for s in ["signal_detail", "signal_summary", "association_source"]]
    if not np.isfinite(detail.positive_signal_index.to_numpy(float)).all():
        raise ValueError("Signal means require all finite molecular observations")
    means = detail.groupby("target").positive_signal_index.mean()
    summary[SIGNAL_COLUMN] = summary.target.map(means)
    association[SIGNAL_COLUMN] = association.target.map(means)
    public = OUT.parents[1] / "public_data_control"
    source = public / "BRD4_MAPK14_sEH_CAIX_PARP2_DDR1_AuroraA_positive_signal_index_NSC1_reference" / "positive_signal_index_vs_DeepCoyFT_gain_association_DUDE_AUPRC_source_data.csv"
    gains = pd.read_csv(source).set_index("target", verify_integrity=True)
    models = pd.read_csv(public / "finetune_effectiveness_quadrant_plots" / "DeepCoyFT_vs_Cold_matched_baseline_vs_gain_target_mean_values.csv")
    matched = models.loc[models.test_set.eq("DUD-E test") & models.protein.isin(TARGETS)]
    group = matched.groupby("protein").delta_AUPRC
    assert len(matched)==49 and not matched.duplicated(["protein","model"]).any()
    assert group.count().eq(7).all() and gains.AUPRC_test.eq("DUD-E test").all()
    assert np.allclose(group.mean().reindex(gains.index), gains.mean_delta_AUPRC)
    association["mean_delta_AUPRC"] = association.target.map(gains.mean_delta_AUPRC)
    association["median_delta_AUPRC"] = association.target.map(group.median())
    association.rename(columns={"test_set":"EF1_test"}, inplace=True)
    association["AUPRC_test"] = "DUD-E test"
    stats, leave_one_out = mean_signal_statistics(association)
    qa_path = OUT / f"{STEM}_QA.json"
    qa = json.loads(qa_path.read_text())
    bb_input = BB_SOURCE if BB_SOURCE.is_file() else OUT / f"{STEM}_BB_source_data.csv"
    if bb_input != BB_SOURCE:
        if hashlib.sha256(bb_input.read_bytes()).hexdigest() != qa["C_display_data_sha256"]:
            raise ValueError("Saved BB display data differs from the audited figure source")
    all_bb = pd.read_csv(bb_input)
    data = all_bb.loc[all_bb.target.isin(TARGETS)].copy()
    if len(data) != 21 or data.duplicated(["target", "cycle"]).any():
        raise ValueError("Expected exactly seven targets by three cycles")
    valid = data.loc[data.cycle_encoded]
    if not np.allclose(valid.most_frequent_BB_fraction, valid.top_BB_count / valid.annotated_molecules):
        raise ValueError("BB fractions do not reproduce integer counts")
    if not association.n_model_test_pairs.eq(7).all() or not association.EF1_test.eq("DeepCoy test").all():
        raise ValueError("Unexpected B gain denominators")
    if set(detail.target) != set(TARGETS) or set(association.target) != set(TARGETS):
        raise ValueError("A/B target population changed")
    fig = build_ab(detail, summary.set_index("target").loc[TARGETS], association, stats)
    c_panels, labels = add_c(fig, data)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax, label in labels:
        box, panel = label.get_window_extent(renderer), ax.get_window_extent(renderer)
        if box.x0 < panel.x0 or box.x1 > panel.x1:
            raise ValueError(f"C percentage label exceeds panel: {label.get_text()}")
    for artist in fig.findobj(match=matplotlib.text.Text):
        if artist.get_visible() and artist.get_text():
            box = artist.get_window_extent(renderer)
            if box.x0 < -1 or box.y0 < -1 or box.x1 > fig.bbox.width + 1 or box.y1 > fig.bbox.height + 1:
                raise ValueError(f"Text exceeds page: {artist.get_text()}")
    caption_path = OUT / f"{STEM}_caption.txt"
    caption = caption_path.read_text()
    backup = OUT / "backups" / datetime.now().strftime("before_mean_signal_export_%Y%m%d_%H%M%S_%f")
    backup.mkdir(parents=True)
    for path in OUT.iterdir():
        if path.is_file() and (path.name.startswith(STEM) or path.name.startswith("图4.")):
            shutil.copy2(path, backup / path.name)
    fig.savefig(OUT / "图4.pdf", facecolor="white")
    fig.savefig(OUT / "图4.svg", facecolor="white")
    fig.savefig(OUT / "图4.png", dpi=600, facecolor="white")
    fig.savefig(OUT / "图4.tiff", dpi=600, facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(OUT / f"{STEM}_preview.png", dpi=300, facecolor="white")
    plt.close(fig)
    association.to_csv(OUT / f"{STEM}_association_source.csv", index=False)
    stats.to_csv(OUT / f"{STEM}_statistics.csv", index=False)
    leave_one_out.to_csv(OUT / f"{STEM}_mean_signal_leave_one_target_out.csv", index=False)
    if bb_input == BB_SOURCE:
        data.to_csv(OUT / f"{STEM}_BB_source_data.csv", index=False)
    caption = caption.replace("; CK1\u03b1, 1,557; CK1\u03b4, 1,612", "")
    caption = caption.replace("; CK1\u03b1 Cycle 3, 99.8% (1,554/1,557); CK1\u03b4 Cycle 1, 99.9% (1,610/1,612); CK1\u03b4 Cycle 2, 99.8% (1,609/1,612); CK1\u03b4 Cycle 3, 99.9% (1,610/1,612)", "")
    caption = caption.replace("HitGen IDs are namespaced by sublibrary. ", "")
    caption = caption.replace("C uses nine-target deduplicated training positives only", "C uses deduplicated training positives for the same seven targets only")
    before_b, remainder = caption.split(" B, ", 1)
    _, after_b = remainder.split("\n\nBuilding-block", 1)
    before_b = before_b.replace("median of the final selected", "arithmetic mean of the final selected")
    before_b = before_b.replace("Numbers show medians.", "Numbers show means; no error bars are displayed.")
    caption = before_b + " B, Relationships between target-level mean DEL signal and mean AUPRC gain on the DUD-E test or EF1% gain on the DeepCoy test. Signal means are arithmetic means of per-molecule log2 indices, not log2 of raw-signal means. Gains are matched cold_v4 versus DeepCoy FT differences, averaged equally across seven models per target. Each point is one target (n=7), not a model replicate. Spearman correlations and exact two-sided permutation P values were recalculated over all 5,040 target-label assignments for the mean signal. Rho annotations are omitted at the user's request; exact P and target counts remain visible. Holm-adjusted values for the two endpoints and leave-one-target-out analyses are supplied in source data. Lines are descriptive linear fits recalculated from the mean signal. Assay-specific signal definitions differ, so the association is exploratory and not causal. DeepCoy FT uses DEL positives and DeepCoy negatives.\n\nBuilding-block" + after_b
    caption_path.write_text(caption, encoding="utf-8")
    qa.update({"populations": {"AB": "Original seven-target signal observations", "C": "Seven-target training positives"},
               "C_panels": c_panels,
               "exclusion_rule": "Exclude CK1a and CK1d from C at the user's explicit request; no A/B observations removed",
               "C_used_verified_display_source": bb_input != BB_SOURCE,
               "C_display_data_sha256": hashlib.sha256((OUT / f"{STEM}_BB_source_data.csv").read_bytes()).hexdigest(),
               "previous_version_backup": str(backup.relative_to(OUT)),
               "A_B_data_and_statistics_changed": True,
               "scientific_values_changed": True,
               "latest_revision": "B AUPRC uses matched DUD-E gains; EF1% unchanged.", "AUPRC_source": str(source),
               "figure_mm": [177.8, FIGURE_HEIGHT_MM],
               "BC_gap_reduction_mm": BC_GAP_REDUCTION_MM,
               "BC_label_to_heading_gap_mm": round(fig._bc_gap_mm, 2),
               "A_and_C_data_unchanged": True,
               "A_raw_observations_and_ECDF_unchanged": True,
               "A_signal_center": "Arithmetic mean of per-molecule log2 indices; points only, no uncertainty bars",
               "C_data_unchanged": True,
               "B_gain_values_unchanged": False,
               "B_signal_center": "Mean, matching panel A",
               "B_spearman_annotation_visible": False,
               "B_exact_p_annotation_visible": True,
               "B_test_set": {"AUPRC":"DUD-E test", "EF1%":"DeepCoy test"}, "B_n_models_per_target": 7,
               "B_statistics_and_label_layout": {"statistics": stats.to_dict("records"), "label_offsets": fig._gain_label_audit},
               "review_limits": "A and C populations differ; B is exploratory across seven targets with assay-specific signal definitions. Exact permutation P values are not evidence of causality."})
    qa["source_rows"]["BB"] = len(data)
    if bb_input == BB_SOURCE:
        qa["C_source_sha256"] = hashlib.sha256(BB_SOURCE.read_bytes()).hexdigest()
        qa["excluded_observations"] = len(all_bb) - len(data)
        qa["source_rows"]["BB_before_target_filter"] = len(all_bb)
    qa_path.write_text(json.dumps(qa, indent=2) + "\n")
    print(json.dumps({"BB_rows": len(data), "C_points": len(valid), "backup": str(backup), "output": str(OUT / "图4.png")}, indent=2))


if __name__ == "__main__":
    main()
