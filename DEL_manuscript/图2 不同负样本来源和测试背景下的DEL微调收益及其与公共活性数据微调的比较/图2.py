#!/usr/bin/env python3
"""Add the requested all-hit molecule/scaffold overlap panels to the gain figure."""

import json
from datetime import datetime
from pathlib import Path
import shutil
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2] / "public_data_control"))
import plot_public_del_and_negative_source_combined as gains

OUT = Path(__file__).resolve().parent
STEM = "PublicControl_vs_DEL_negative_source_gains_and_top1_overlap_ABCDEFGHIJ"
WIDTH_MM, HEIGHT_MM = 183, 247
TOP_MM, BOTTOM_MM = 183, 64
ORDER = ["BRD4", "CAIX", "sEH", "PARP2", "AuroraA", "DDR1", "MAPK14", "CK1a", "CK1d"]
CATEGORIES = ["DeepCoy FT only", "Shared", "Public-control FT only"]
OVERLAP_COLORS = ["#91BBD8", "#86B99B", "#E5B58D"]
SOURCE_STEM = "All7_models_all9_targets_DeepCoyFT_vs_PublicControlFT_overlap_nonoverlap_counts"
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                     "font.size": 6.5, "pdf.fonttype": 42, "svg.fonttype": "none",
                     "axes.linewidth": .6, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})


def load_overlap():
    paths = {"overlap_summary": gains.PUBLIC / f"{SOURCE_STEM}_target_union_summary.csv",
             "overlap_reference_image": gains.PUBLIC / f"{SOURCE_STEM}.png",
             "molecule_detail": gains.PUBLIC / "All7_models_all9_targets_DeepCoyFT_vs_PublicControlFT_top1_active_overlap_scaffold_molecule_detail.csv",
             "scaffold_detail": gains.PUBLIC / "All7_models_all9_targets_DeepCoyFT_vs_PublicControlFT_top1_active_overlap_scaffold_scaffold_detail.csv"}
    table = pd.read_csv(paths["overlap_summary"])
    selected = table.loc[table.scope.isin(["All top 1% molecules", "All top 1% scaffolds"])].copy()
    if len(selected) != 18 or selected.duplicated(["target", "scope"]).any():
        raise ValueError("Expected eighteen target/scope rows for original A/B")
    if not selected[CATEGORIES + ["union_total"]].ge(0).all().all():
        raise ValueError("Negative overlap counts")
    if not selected[CATEGORIES].sum(axis=1).eq(selected.union_total).all():
        raise ValueError("Stack counts do not sum to union totals")
    for scope, role, entity in [("All top 1% molecules", "molecule_detail", "canonical_smiles"),
                                 ("All top 1% scaffolds", "scaffold_detail", "murcko_scaffold")]:
        columns = ["target", "model", entity, "in_deepcoy_ft_top1_active", "in_public_ft_top1_active"]
        detail = pd.read_csv(paths[role], usecols=columns)
        for column in columns[-2:]:
            if not detail[column].isin([True, False]).all():
                raise ValueError("Nonboolean overlap membership")
        if set(detail.model) != set(gains.MODELS):
            raise ValueError("Overlap detail does not contain all seven models")
        grouped = detail.groupby(["target", entity], as_index=False)[columns[-2:]].max()
        for target in ORDER:
            sub = grouped.loc[grouped.target.eq(target)]
            a, b = sub[columns[-2]], sub[columns[-1]]
            counts = [int((a & ~b).sum()), int((a & b).sum()), int((~a & b).sum())]
            row = selected.loc[selected.target.eq(target) & selected.scope.eq(scope)].iloc[0]
            if counts != row[CATEGORIES].astype(int).tolist():
                raise ValueError(f"Target union disagrees with molecule/scaffold memberships: {target}/{scope}")
    return selected, paths


def draw_overlap(subfig, table):
    subfig.legend(handles=[Patch(facecolor=c, label=label) for c, label in zip(OVERLAP_COLORS, CATEGORIES)],
                  loc="lower center", bbox_to_anchor=(.54, .02), ncol=3, fontsize=6,
                  columnspacing=1.3, handlelength=1.5, borderaxespad=0)
    audits = []
    for i, (letter, scope, title, xlabel) in enumerate([
            ("I", "All top 1% molecules", "All top 1% active molecules", "Unique molecules"),
            ("J", "All top 1% scaffolds", "All top 1% active scaffolds", "Unique Murcko scaffolds")]):
        ax = subfig.add_axes([.10 + .49 * i, .25, .365, .61])
        ax.set_title(f"{letter}  {title}", loc="left", fontsize=7.5, fontweight="bold", pad=6)
        sub = table.loc[table.scope.eq(scope)].set_index("target").reindex(ORDER)
        if sub[CATEGORIES].isna().any().any():
            raise ValueError("Missing target counts")
        left = np.zeros(9)
        maximum = float(sub.union_total.max())
        labels = []
        for category, color in zip(CATEGORIES, OVERLAP_COLORS):
            values = sub[category].to_numpy(float)
            bars = ax.barh(np.arange(9), values, left=left, height=.68, color=color,
                           edgecolor="white", linewidth=.4, zorder=3)
            if not np.array_equal(np.array([b.get_width() for b in bars]), values):
                raise ValueError("Stack segment width differs from source")
            for y, (value, start) in enumerate(zip(values, left)):
                if value > 0 and value >= maximum * .06:
                    labels.append(ax.text(start + value / 2, y, f"{value:.0f}", ha="center", va="center",
                                          fontsize=5.2, color="#20252B", fontweight="bold"))
            left += values
        for y, total in enumerate(sub.union_total):
            labels.append(ax.text(total + maximum * .015, y, f"n={int(total)}", va="center",
                                  fontsize=5.3, color="#333333"))
        ax.set_xlim(0, maximum * 1.22)
        ax.set_ylim(8.7, -.7)
        ax.set_yticks(range(9), [gains.DISPLAY_TARGET.get(t, t) for t in ORDER])
        ax.tick_params(axis="y", labelsize=6, length=0, pad=3)
        ax.tick_params(axis="x", labelsize=6, length=2.5, pad=2)
        ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
        ax.set_xlabel(xlabel, fontsize=6.2, labelpad=3)
        ax.grid(axis="x", color="#E2E5E9", linewidth=.45)
        ax.set_axisbelow(True)
        audits.append({"panel": letter, "source_panel": "AB"[i], "scope": scope,
                       "target_rows": 9, "stack_segments": 27, "source_counts_unchanged": True,
                       "union_sum": int(sub.union_total.sum()), "visible_label_artists": labels})
    return audits


def check_layout(fig, upper, lower, overlap_audit):
    # Locator ticks outside the visible limits have no marks in the exported plot.
    for subfig in [upper, lower]:
        for ax in subfig.axes:
            for getter, setter, limits in [(ax.get_xticks, ax.set_xticks, ax.get_xlim()),
                                           (ax.get_yticks, ax.set_yticks, ax.get_ylim())]:
                ticks = np.asarray(getter())
                low, high = sorted(limits)
                valid = (ticks >= low) & (ticks <= high)
                if not valid.all():
                    setter(ticks[valid])
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for subfig in [upper, lower]:
        for artist in subfig.findobj(match=mpl.text.Text):
            if artist.get_visible() and artist.get_text():
                box = artist.get_window_extent(renderer)
                if box.x0 < -1 or box.x1 > fig.bbox.width + 1 or box.y0 < subfig.bbox.y0 - 1 or box.y1 > subfig.bbox.y1 + 1:
                    raise ValueError(f"Text outside page/subfigure: {artist.get_text()}")
                if artist.get_fontsize() < 5:
                    raise ValueError("Font below five points")
        for legend in subfig.legends:
            box = legend.get_window_extent(renderer)
            if any(box.overlaps(ax.get_tightbbox(renderer)) for ax in subfig.axes):
                raise ValueError("Legend overlaps axes or labels")
    for record in overlap_audit:
        occupied = []
        for label in record.pop("visible_label_artists"):
            box = label.get_window_extent(renderer)
            if any(box.overlaps(other) for other in occupied):
                raise ValueError(f"Overlap count labels collide in panel {record['panel']}")
            occupied.append(box)
        record["count_label_collisions"] = False
    model_legend = upper.legends[-1].get_window_extent(renderer)
    overlap_title_top = max(ax.get_tightbbox(renderer).y1 for ax in lower.axes)
    title_gap_mm = (model_legend.y0 - overlap_title_top) / fig.dpi * 25.4
    overlap_legend = lower.legends[0].get_window_extent(renderer)
    xlabel_bottom = min(ax.xaxis.label.get_window_extent(renderer).y0 for ax in lower.axes)
    legend_gap_mm = (xlabel_bottom - overlap_legend.y1) / fig.dpi * 25.4
    if title_gap_mm < 2 or legend_gap_mm < 2:
        raise ValueError(f"Insufficient legend clearance: model/title={title_gap_mm:.2f}, axis/overlap={legend_gap_mm:.2f} mm")
    return {"model_legend_to_IJ_titles_mm": title_gap_mm,
            "IJ_axis_labels_to_overlap_legend_mm": legend_gap_mm,
            "overlap_legend_position": "Below I-J; model legend stays below F-H"}


def backup_outputs():
    files = [p for p in OUT.glob(f"{STEM}*") if p.is_file()]
    if not files:
        return None
    folder = OUT / "backups" / datetime.now().strftime("before_legend_spacing_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    for path in files:
        shutil.copy2(path, folder / path.name)
    return str(folder.relative_to(OUT))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    first, second, fractions, bedroc, matrix, records, prior_audit, paths, manifest = gains.load_sources()
    table, overlap_paths = load_overlap()
    oldpaths = {"old_public_data": gains.OUT / f"{gains.STEM}_public_DEL_source_data.csv",
                "old_negative_data": gains.OUT / f"{gains.STEM}_negative_source_data.csv",
                "old_panel_mapping": gains.OUT / f"{gains.STEM}_panel_mapping.csv",
                "old_figure_QA": gains.OUT / f"{gains.STEM}_QA.json"}
    pd.testing.assert_frame_equal(first, pd.read_csv(oldpaths["old_public_data"]))
    pd.testing.assert_frame_equal(second, pd.read_csv(oldpaths["old_negative_data"]))
    additions = {**overlap_paths, **oldpaths}
    manifest += [{"role": role, "path": str(path.relative_to(gains.BASE)), "sha256": gains.digest(path)}
                 for role, path in additions.items()]
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4), facecolor="white")
    upper, lower = fig.subfigures(2, 1, height_ratios=[TOP_MM, BOTTOM_MM], hspace=0)
    negative_records = gains.draw_negative(upper, second)
    gains.draw_heatmaps(upper, fractions, matrix)
    gains.draw_public(upper, first, records, recall_title="H  Recall@1%")
    overlap_audit = draw_overlap(lower, table)
    spacing = check_layout(fig, upper, lower, overlap_audit)
    backup = backup_outputs()
    stem = OUT / STEM
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")
    fig.savefig(stem.with_suffix(".png"), dpi=600, facecolor="white")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(OUT / f"{STEM}_preview.png", dpi=300, facecolor="white")
    for extension in ["pdf", "svg", "png", "tiff"]:
        shutil.copy2(stem.with_suffix("."+extension), OUT / ("图2."+extension))
    width, height = fig.get_size_inches()
    fig.savefig(OUT / f"{STEM}_legend_spacing_detail.png", dpi=300, facecolor="white",
                bbox_inches=Bbox.from_extents(0, 0, width, height * .335))
    plt.close(fig)
    for role, suffix in [("old_public_data", "public_DEL_source_data"), ("old_negative_data", "negative_source_data")]:
        shutil.copy2(oldpaths[role], OUT / f"{STEM}_{suffix}.csv")
    table.to_csv(OUT / f"{STEM}_IJ_overlap_source_data.csv", index=False)
    pd.DataFrame(negative_records).to_csv(OUT / f"{STEM}_ABC_group_means_and_counts.csv", index=False)
    fractions.to_csv(OUT / f"{STEM}_D_winning_fractions.csv")
    bedroc.to_csv(OUT / f"{STEM}_E_BEDROC_means_and_counts.csv", index=False)
    mapping = pd.read_csv(oldpaths["old_panel_mapping"]).to_dict("records")
    mapping += [{"display_panel": r["panel"], "source_panel": r["source_panel"],
                 "content": r["scope"] + ": DEL-only/shared/public-only; union across seven models"} for r in overlap_audit]
    pd.DataFrame(mapping).to_csv(OUT / f"{STEM}_panel_mapping.csv", index=False)
    pd.DataFrame(manifest).to_csv(OUT / f"{STEM}_source_manifest.csv", index=False)
    for item in manifest:
        if gains.digest(gains.BASE / item["path"]) != item["sha256"]:
            raise ValueError("Input changed during composition")
    oldqa = json.loads(oldpaths["old_figure_QA"].read_text())
    qa = {"claim": "Display negative-source sensitivity, public-versus-DEL gains, and overlap of their selected active chemical sets",
          "archetype": "Quantitative grid", "backend": "Python/matplotlib", "dimensions_mm": [WIDTH_MM, HEIGHT_MM],
          "raster_dpi": 600, "minimum_font_pt": 5, "reuse_level": "Native vector structural adaptation of supplied figures",
          "layout": "Original A-H above; supplied overlap A/B below as I/J", "upper_band_mm": TOP_MM,
          "layout_revision": "Move overlap legend below I-J, move I-J upward and increase their height; retain model legend below F-H. Union-count explanation remains in the caption.",
          "H_title_revision": "Remove the parenthetical percentage-points line from H only; numeric recall-gain values and units are unchanged.",
          "legend_clearance": spacing, "previous_layout_backup": backup,
          "lower_band_mm": BOTTOM_MM, "all_original_files_preserved": True, "original_AH_data_unchanged": True,
          "original_IJ_counts_unchanged": True, "overlap_details_independently_reconciled": True,
          "source_selection": "Only original overlap A/B requested; gained-vs-Original C/D intentionally not included",
          "displayed_overlap_rows": len(table), "IJ_panels": overlap_audit, "public_DEL_panels": records,
          "negative_source_groups": negative_records, "panel_mapping": mapping,
          "uncertainty": "Descriptive model-target outcomes and set-union counts; no inferential intervals fabricated",
          "IJ_scope": "All top-1%-selected actives, not newly gained versus cold or Original. Shared membership is assessed after union across models; it need not come from the same model",
          "inherited_AH_QA": oldqa, "source_manifest": manifest,
          "static_warning_review": "Explicit 183 x 247 mm dimensions. Source-code width detection may not resolve variables. No seed-level uncertainty available."}
    (OUT / f"{STEM}_QA.json").write_text(json.dumps(qa, indent=2) + "\n")
    caption = (gains.OUT / f"{gains.STEM}_legend.txt").read_text().strip()
    caption += ("\n\nI-J, Original overlap panels A-B: all top-1%-selected active molecules and their "
                "Murcko scaffolds, respectively, on the DeepCoy test. For each target and each FT method, "
                "sets are unioned across seven models and each molecule/scaffold counted once. Blue, "
                "DeepCoy FT only; green, shared; apricot, public-control FT only. Segment counts sum to "
                "the displayed union total n. Shared identity is defined after cross-model union and does "
                "not require selection by the same model. These are all selected actives, not newly gained "
                "actives versus cold or Original, nor novel-scaffold counts. Only source panels A-B are "
                "included; source gained-vs-Original C-D are intentionally omitted. No source numerical "
                "values, baseline selections, top-1% rules, or scaffold definitions were changed.\n")
    (OUT / f"{STEM}_legend.txt").write_text(caption)
    print(stem.with_suffix(".pdf"))
    print("Verified: original A-H unchanged; 18 overlap rows / 54 stack segments added as I-J.")


if __name__ == "__main__":
    main()
