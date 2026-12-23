#!/usr/bin/env python3
"""Combine existing gain matrices, baseline associations and coverage without rescoring."""

import hashlib
import json
from datetime import datetime
from pathlib import Path
import shutil
import sys

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ANALYSIS_DIR = OUT.parents[1] / "public_data_control"
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

from plot_finetune_gain_dotmatrices_by_testset import (
    MODEL_ORDER, TARGET_ORDER, print_safe_diverging_cmap,
)
from plot_selected_baseline_gain_coverage_equal_halves import (
    ACTUAL_TEST, add_selected_panels,
)
from plot_baseline_gain_and_kinase_coverage_AB import place_names
from plot_matched_baseline_gain_and_kinase_coverage_AB import (
    BASE, DISPLAY, OUT as LOWER_DIR, SOURCE, STEM as LOWER_STEM,
    load_sources,
)
from plot_test_active_all9_kinase_train_coverage import (
    SOURCE as COVERAGE_SOURCE, draw_coverage, load_coverage,
)


STEM = "DEL_FT_gain_dotmatrix_baseline_and_kinase_coverage_ABCDEFGH"
WIDTH_MM, HEIGHT_MM = 183, 216
UPPER_MM, LOWER_MM, ORIGINAL_LOWER_MM = 90, 126, 135
COVERAGE_TITLE_OFFSET_PT = 5
DOT_STEM = "DeepCoyFT_vs_Cold_DeepCoyTest_AUPRC_EF1_Recall1_ABC_compact_dotmatrix"
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 7,
    "pdf.fonttype": 42, "svg.fonttype": "none", "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def draw_dotmatrices(fig, panels):
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 0.045], left=0.105, right=0.985,
                           bottom=0.115, top=0.80, wspace=0.17, hspace=0.70)
    xx, yy = np.meshgrid(np.arange(7), np.arange(9))
    audit, exports = [], []
    for i, (letter, data, column, title, units) in enumerate(panels):
        sub = data.loc[data.test_set.eq("DeepCoy test")].copy()
        if len(sub) != 63 or sub.duplicated(["protein", "model"]).any():
            raise ValueError("Expected 63 unique dot-matrix cells")
        matrix = sub.pivot(index="protein", columns="model", values=column).reindex(
            index=TARGET_ORDER, columns=MODEL_ORDER)
        values = matrix.to_numpy(float)
        if not np.isfinite(values).all():
            raise ValueError("Missing or nonfinite dot-matrix value")
        maximum = np.max(np.abs(values))
        if maximum <= 0:
            raise ValueError("Nonzero color-scale range required")
        ax = fig.add_subplot(grid[0, i])
        sc = ax.scatter(xx.ravel(), yy.ravel(), c=values.ravel(), s=86,
                        cmap=print_safe_diverging_cmap(),
                        norm=TwoSlopeNorm(vmin=-maximum, vcenter=0, vmax=maximum),
                        edgecolor="#AEB4B8", linewidth=0.45)
        ax.set_xlim(-0.55, 6.55)
        ax.set_ylim(8.55, -0.55)
        ax.set_xticks(range(7), MODEL_ORDER, rotation=55, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(9))
        ax.set_yticklabels([DISPLAY.get(t, t) for t in TARGET_ORDER] if i == 0 else [])
        ax.tick_params(axis="x", labelsize=6.2, length=0, pad=2)
        ax.tick_params(axis="y", labelsize=6.5, length=0, pad=2)
        ax.set_title(f"{letter}  {title}", loc="left", fontsize=8.5, fontweight="bold", pad=7)
        ax.set_axisbelow(True)
        ax.grid(color="#E7E9EA", linewidth=0.45)
        for spine in ax.spines.values():
            spine.set_visible(False)
        cb = fig.colorbar(sc, cax=fig.add_subplot(grid[1, i]), orientation="horizontal")
        cb.set_ticks([-maximum, 0, maximum])
        cb.ax.tick_params(labelsize=6, length=2, pad=1)
        cb.set_label(units, fontsize=6.2, labelpad=1)
        cb.outline.set_linewidth(0.5)
        audit.append({"panel": letter, "cells": 63, "source_column": column,
                      "color_limits": [-float(maximum), float(maximum)]})
        part = sub[["protein", "model", "test_set", column]].rename(columns={column: "value"})
        part["panel"], part["metric"] = letter, title
        exports.append(part)
    fig.text(0.55, 0.97, "DEL fine-tuning gains across targets and models\nunder the DeepCoy setting",
             ha="center", va="top", fontsize=9.5, fontweight="bold", linespacing=1.2)
    return audit, pd.concat(exports, ignore_index=True)


def backup_existing_outputs():
    files = [path for path in OUT.iterdir()
             if path.is_file() and (path.name.startswith(STEM) or path.name.startswith("图3."))]
    if not files:
        return None
    folder = OUT / "backups" / datetime.now().strftime("before_fig3_export_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    for path in files:
        shutil.copy2(path, folder / path.name)
    return folder


def main():
    paths = {
        "dotmatrix_reference": SOURCE / f"{DOT_STEM}.png",
        "lower_reference": LOWER_DIR / f"{LOWER_STEM}_preview.png",
        "dotmatrix_AB_data": SOURCE / "DeepCoyFT_vs_Cold_quadrant_values.csv",
        "dotmatrix_C_data": SOURCE / "DeepCoyFT_vs_Cold_DeepCoyTest_Recall1_values.csv",
        "lower_DE_data": LOWER_DIR / f"{LOWER_STEM}_A_source.csv",
        "lower_FGH_data": COVERAGE_SOURCE / "all9_active_decoy_reference_coverage_summary.csv",
        "lower_FGH_reference": COVERAGE_SOURCE / "reference_summary.csv",
        "lower_QA": LOWER_DIR / f"{LOWER_STEM}_qa.json",
    }
    manifest = [{"role": role, "path": str(path.relative_to(BASE)), "sha256": sha256(path)}
                for role, path in paths.items()]
    data = pd.read_csv(paths["dotmatrix_AB_data"])
    recall = pd.read_csv(paths["dotmatrix_C_data"]).rename(columns={
        "target": "protein", "delta_Recall1_percentage_points": "delta_Recall1_pp"})
    _, means, correlations, _, lower_manifest = load_sources()
    coverage, _ = load_coverage()
    if not coverage["mean"].between(0, 1).all():
        raise ValueError("Expected a finite mean Tanimoto similarity in [0, 1] for each target")
    old_means = pd.read_csv(paths["lower_DE_data"])
    pd.testing.assert_frame_equal(old_means, means.loc[means.test_set.eq(ACTUAL_TEST)].reset_index(drop=True))
    prior_qa = json.loads(paths["lower_QA"].read_text())
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4), facecolor="white")
    upper, lower = fig.subfigures(2, 1, height_ratios=[UPPER_MM, LOWER_MM], hspace=0)
    dot_audit, dot_source = draw_dotmatrices(upper, [
        ("A", data, "delta_AUPRC", "Delta AUPRC", "Delta AUPRC"),
        ("B", data, "delta_EF1%", "Delta EF1%", "Delta EF1%"),
        ("C", recall, "delta_Recall1_pp", "Delta Recall@1%", "Percentage points"),
    ])
    selected, scatter_audit = add_selected_panels(lower, means, correlations)
    # Remove only unused top margin from the lower band; preserve panel sizes in mm.
    lower_scale = ORIGINAL_LOWER_MM / LOWER_MM
    for ax in lower.axes:
        x, y, width, height = ax.get_position().bounds
        ax.set_position([x, y * lower_scale, width, height * lower_scale])
        for annotation in list(ax.texts):
            if isinstance(annotation, mpl.text.Annotation):
                annotation.remove()
        for line in list(ax.lines):
            if line.get_color() == "#9AA1A7":
                line.remove()
    for artist in list(lower.texts):
        if artist.get_text() == "A":
            artist.remove()
    for letter, ax, record in zip("DE", lower.axes, scatter_audit):
        ax.set_title(f"{letter}  {ax.get_title()}", fontsize=8, fontweight="bold", pad=7, loc="center")
        record["panel"] = letter
    fig.canvas.draw()
    for ax, record in zip(lower.axes, scatter_audit):
        metric = record["metric"]
        safe = selected.rename(columns={f"cold_{metric}": "xvalue", f"delta_{metric}": "yvalue"}).copy()
        safe["protein"] = safe.protein.map(lambda t: DISPLAY.get(t, t))
        reserved = next(t for t in ax.texts if t.get_text().startswith("Spearman rho"))
        record["label_offsets"] = place_names(fig, ax, safe, "xvalue", "yvalue", reserved)
        reserved.remove()
        record["spearman_annotation_visible"] = False
    title_offset = COVERAGE_TITLE_OFFSET_PT * 25.4 / (72 * LOWER_MM)
    bar_audit = draw_coverage(
        lower, coverage, axes_bottom=0.085 * lower_scale, axes_height=0.300 * lower_scale,
        title_y=0.445 * lower_scale + title_offset, legend_y=0.495 * lower_scale,
        letters="FGH", similarity_statistic="mean",
    )
    for letter, record in zip("FGH", bar_audit):
        record["panel"] = letter
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    coverage_title_gaps = []
    for title, ax in zip(lower.texts, lower.axes[-3:]):
        group_top = max(text.get_window_extent(renderer).y1 for text in ax.texts
                        if text.get_text() in {"Kinase", "Nonkinase"})
        gap = (title.get_window_extent(renderer).y0 - group_top) * 72 / fig.dpi
        if gap <= 0:
            raise ValueError(f"Panel {title.get_text()[0]} title overlaps the group labels")
        coverage_title_gaps.append(gap)
    colorbar_bottom = min(ax.get_tightbbox(renderer).y0 for ax in upper.axes[1::2])
    scatter_top = max(ax.get_tightbbox(renderer).y1 for ax in lower.axes[:2])
    matrix_scatter_gap_mm = (colorbar_bottom - scatter_top) / fig.dpi * 25.4
    if matrix_scatter_gap_mm < 3:
        raise ValueError(f"Insufficient colorbar/scatter clearance: {matrix_scatter_gap_mm:.2f} mm")
    for artist in fig.findobj(match=mpl.text.Text):
        if artist.get_visible() and artist.get_text():
            box = artist.get_window_extent(renderer)
            if box.x0 < -1 or box.y0 < -1 or box.x1 > fig.bbox.width + 1 or box.y1 > fig.bbox.height + 1:
                raise ValueError(f"Text outside figure: {artist.get_text()}")
    # Check that all subfigure content remains within its assigned vertical band.
    for subfig in [upper, lower]:
        bounds = subfig.bbox
        for artist in subfig.findobj(match=mpl.text.Text):
            if artist.get_visible() and artist.get_text():
                box = artist.get_window_extent(renderer)
                if box.y0 < bounds.y0 - 1 or box.y1 > bounds.y1 + 1:
                    raise ValueError(f"Text crosses composition band: {artist.get_text()}")
    OUT.mkdir(exist_ok=True)
    backup = backup_existing_outputs()
    if backup is not None:
        pd.testing.assert_frame_equal(pd.read_csv(backup / f"{STEM}_ABC_source_data.csv"), dot_source)
        pd.testing.assert_frame_equal(pd.read_csv(backup / f"{STEM}_DE_source_data.csv"), selected.reset_index(drop=True))
    stem = OUT / "图3"
    fig.savefig(stem.with_suffix(".png"), dpi=600, facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(OUT / f"{STEM}_preview.png", dpi=300, facecolor="white")
    width, height = fig.get_size_inches()
    fig.savefig(OUT / f"{STEM}_spacing_detail.png", dpi=300, facecolor="white",
                bbox_inches=Bbox.from_extents(0, height * .48, width, height * .70))
    plt.close(fig)
    dot_source.to_csv(OUT / f"{STEM}_ABC_source_data.csv", index=False)
    shutil.copy2(paths["lower_DE_data"], OUT / f"{STEM}_DE_source_data.csv")
    coverage.to_csv(OUT / f"{STEM}_FGH_source_data.csv", index=False)
    pd.DataFrame(manifest).to_csv(OUT / f"{STEM}_source_manifest.csv", index=False)
    for item in manifest:
        if sha256(BASE / item["path"]) != item["sha256"]:
            raise ValueError("Source asset changed during composition")
    legacy = data.loc[data.test_set.eq("DeepCoy test") & data.cold_source_state.ne("Cold / DeepCoy test"),
                      ["protein", "model", "cold_source_state"]]
    qa = {"claim": "Display the existing model-target gains alongside baseline associations and chemical-space coverage",
          "backend": "Python/matplotlib", "archetype": "Quantitative grid: three matrices, two scatter panels and three bar panels",
          "dimensions_mm": [WIDTH_MM, HEIGHT_MM], "raster_dpi": 600,
          "dotmatrix_panels": dot_audit, "scatter_panels": scatter_audit, "bar_panels": bar_audit,
          "source_counts": {"matrix_cells": len(dot_source), "scatter_targets": len(selected), "coverage_rows": len(coverage)},
          "coverage_display": {"rendered_query_set": "Test actives", "reference": "kinase_train",
                               "rendered_rows": len(coverage),
                               "rendered_bar_values": len(coverage) * len(bar_audit)},
          "excluded_source_observations": 0, "original_assets": "Source assets preserved; prior composition saved in backups",
          "previous_layout_backup": str(backup.relative_to(OUT)) if backup else None,
          "spacing_revision": {"removed_unused_margin_mm": 9, "colorbar_to_scatter_title_gap_mm": matrix_scatter_gap_mm,
                               "coverage_title_offset_pt": COVERAGE_TITLE_OFFSET_PT,
                               "min_coverage_title_to_group_gap_pt": min(coverage_title_gaps),
                               "panel_physical_dimensions_preserved": True, "font_sizes_unchanged": True},
          "method": "Native vector redraw using the supplied scripts, not scaled preview-image assembly",
          "layout": "Top A-C matrices (90 mm); bottom band reduced to 126 mm by removing unused top margin; D-E and F-H physical panel dimensions preserved",
          "source_limits": {
              "AB_legacy_cold_test_mismatches": legacy.to_dict("records"),
              "DE_actual_test": prior_qa["actual_test_set_A"],
              "DE_display_title": prior_qa["requested_display_title_A"],
              "DE_title_policy": "Existing title retained from supplied preview; data identifiers are not changed",
              "FGH_scope": "Nine DeepCoy test-active sets against 28,507 eligible unique active molecules "
                           "from other retained protein kinases in HitScreen cold_v4 train, excluding validation.",
              "interpretation": "Composition only; disparate source baselines/test sets are not harmonized and no new causal or cross-panel inference is made",
          },
          "uncertainty": "A-C individual selected model-target outcomes; D-E descriptive means over distinct models; F-H descriptive coverage. No repeated-seed uncertainty is inferred.",
          "static_warning_review": "Bar-value clearance is checked by the coverage drawing helper. The coverage panels summarize finite molecular sets.",
          "text_within_canvas_and_bands": True, "lower_source_manifest": lower_manifest}
    (OUT / f"{STEM}_QA.json").write_text(json.dumps(qa, indent=2) + "\n")
    caption = (
        "A-C, Existing nine-target, seven-model gain matrices for AUPRC, EF1% and Recall@1%, "
        "respectively. Circle sizes are fixed; blue/gray/orange encode negative/near-zero/positive "
        "changes with separate symmetric color scales per metric. Recall changes use percentage "
        "points. D-E, Existing target-mean baseline/gain scatter plots; each point averages seven "
        "models. F-H, Chemical-space coverage of nine DeepCoy test-active sets against the same "
        "28,507 eligible unique active molecules from other retained protein kinases in HitScreen cold_v4 train. "
        "F shows the arithmetic mean of each molecule's maximum Morgan Tanimoto similarity. "
        "G shows the fraction with maximum Tanimoto >= 0.30. H shows the fraction of unique nonempty "
        "Bemis-Murcko scaffolds represented in the reference. A dotted line marks the boundary between "
        "kinase and nonkinase targets.\n\n"
        "Source limitations retained: A-B's legacy ConPLex cold records are labeled DUD-E while "
        "the FT records are DeepCoy. D-E's supplied display title says DeepCoy test but the actual "
        "selected evaluation is DUD-E. This composition preserves these supplied views without "
        "rescoring, correcting or silently reconciling them. They must not be interpreted as one "
        "harmonized DeepCoy evaluation or as causal evidence. EF1% and Recall@1% are closely "
        "related and recall values include upstream EF-based approximations.\n"
    )
    caption += "\nSpearman correlations retained in the record, but not displayed in D-E: " + "; ".join(
        f"{record['panel']} ({record['metric']}), rho = {record['spearman_rho']:.2f}"
        for record in scatter_audit
    ) + ". These descriptive correlations are mathematically coupled to baseline.\n"
    (OUT / f"{STEM}_legend.txt").write_text(caption)
    print(stem.with_suffix(".pdf"))
    print(f"Retained: {len(dot_source)} matrix cells, {2 * len(selected)} scatter points, "
          f"{len(coverage) * len(bar_audit)} test-active bar values")


if __name__ == "__main__":
    main()
