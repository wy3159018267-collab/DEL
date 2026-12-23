#!/usr/bin/env python3
"""Prepare native-vector A-G sources with consistent matched DeepCoy pairs."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parent
BASE = SOURCE.parent.parent
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(BASE))
from analyze_activity_rank_reshaping import (
    TARGETS, MODELS, hit_table, test_reference, read_prediction, rank_predictions,
)
from analyze_targets_all7model_deepcoytest_ef1_chembl_potency import collect_prediction_rows
from analyze_brd4_all7model_score_potency_spearman import PREDICTION_CANDIDATES


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = pd.read_csv(SOURCE / "figure_ABCD_per_model_source_data.csv")
    assert len(pairs) == 62 and not pairs.duplicated(["target", "model"]).any()
    details = pd.read_csv(SOURCE / "all_active_molecule_paired_full_ranks.csv.gz", low_memory=False)
    pairs.to_csv(OUT / "panels_ABEF_source_data.csv", index=False)
    cold_scatter = pairs[["target", "model", "gained_active_n", "gained_active_new_scaffold_n"]].copy()
    cold_scatter["baseline"] = "cold_v4"
    cold_scatter["new_scaffold_fraction"] = np.where(cold_scatter.gained_active_n.gt(0),
        cold_scatter.gained_active_new_scaffold_n / cold_scatter.gained_active_n, np.nan)
    scatter_rows = cold_scatter.to_dict("records")
    audits, missing = [], []
    for target in TARGETS:
        print(f"Original baseline identity check: {target}", flush=True)
        ref, aliases, _ = test_reference(target)
        expected = Counter(zip(ref.canonical_smiles, ref.Y))
        discovered = collect_prediction_rows(target)
        old = pd.read_csv(hit_table(target), low_memory=False)
        for model in MODELS:
            ft = details.loc[details.target.eq(target) & details.model.eq(model) & details.in_top1_ft]
            if not ((pairs.target == target) & (pairs.model == model)).any():
                continue
            values = []
            sub = old.loc[old.model.eq(model) & old.state.eq("Original pretrain")]
            if "prediction_path" in sub:
                values.extend(sub.prediction_path.dropna().unique().tolist())
            sub = discovered.loc[discovered.model_norm.eq(model) & discovered.state_norm.eq("Original pretrain")]
            values.extend(sub.prediction_file.dropna().tolist())
            if target == "BRD4":
                values.extend(str(BASE.parent.parent / p) for p in PREDICTION_CANDIDATES.get((model, "Original pretrain"), []))
            paths = list(dict.fromkeys(Path(p) for p in values if str(p) not in ["", "nan"] and Path(p).is_file()))
            selected = False
            for path in paths:
                try:
                    pred = read_prediction(path, aliases)
                    observed = Counter(zip(pred.canonical_smiles, pred.Y))
                    if observed != expected:
                        raise ValueError(f"Test identity differs: missing={sum((expected-observed).values())}, extra={sum((observed-expected).values())}")
                    active, info = rank_predictions(pred)
                    baseline = active.loc[active.in_top1]
                    gained = ft.loc[~ft.canonical_smiles.isin(baseline.canonical_smiles)]
                    known_scaffolds = set(baseline.murcko_scaffold.dropna())
                    novel = gained.murcko_scaffold.notna() & ~gained.murcko_scaffold.isin(known_scaffolds)
                    scatter_rows.append({"target": target, "model": model, "baseline": "Original pretrain",
                                         "gained_active_n": len(gained), "gained_active_new_scaffold_n": int(novel.sum()),
                                         "new_scaffold_fraction": novel.mean() if len(gained) else np.nan})
                    audits.append({"target": target, "model": model, "source": str(path),
                                   "status": "exact_test_multiset_match", **info})
                    selected = True
                    print(f"  {model}: gain={len(gained)}, novel={int(novel.sum())}", flush=True)
                    break
                except (ValueError, KeyError, pd.errors.ParserError) as exc:
                    audits.append({"target": target, "model": model, "source": str(path), "status": str(exc)})
            if not selected:
                missing.append({"target": target, "model": model, "reason": "no_identity_verified_Original_prediction"})
                print(f"  {model}: unresolved", flush=True)
        pd.DataFrame(audits).to_csv(OUT / "Original_prediction_identity_audit.csv", index=False)
    scatter = pd.DataFrame(scatter_rows)
    scatter["plotted"] = scatter.gained_active_n.gt(0) & scatter.new_scaffold_fraction.notna()
    assert scatter.loc[scatter.new_scaffold_fraction.notna(), "new_scaffold_fraction"].between(0, 1).all()
    scatter.to_csv(OUT / "panels_CD_source_data.csv", index=False)
    pd.DataFrame(missing, columns=["target", "model", "reason"]).to_csv(OUT / "Original_unresolved_pairs.csv", index=False)
    potency = pd.read_csv(SOURCE / "selected_active_potency_coverage_and_summary.csv")
    assert len(potency) == 124
    med = potency.top1_median_reported_best_IC50_Ki_nM
    assert med.loc[med.notna()].gt(0).all()
    potency["p_from_median_IC50_Ki_nM"] = 9 - np.log10(med)
    potency.to_csv(OUT / "panel_G_source_data.csv", index=False)
    # Document every changed value relative to the legacy assembled figure.
    legacy = pd.read_csv(SOURCE.parent / "DeepCoyFT_gain_scaffold_novelty_and_measured_potency_ABC_AB_source_data.csv")
    audit = scatter.merge(legacy[["target", "model", "baseline", "gained_n", "new_scaffold_fraction_among_gained"]],
                          on=["target", "model", "baseline"], how="outer", validate="one_to_one", indicator=True)
    audit["gain_count_difference"] = audit.gained_active_n - audit.gained_n
    audit["new_scaffold_fraction_difference"] = audit.new_scaffold_fraction - audit.new_scaffold_fraction_among_gained
    audit.to_csv(OUT / "legacy_scatter_value_change_audit.csv", index=False)
    facts = {"paired_model_target_n": len(pairs), "Original_verified_n": len(scatter.loc[scatter.baseline.eq("Original pretrain")]),
             "Original_unresolved": missing, "cold_scatter_zero_gain_n": int((scatter.baseline.eq("cold_v4") & ~scatter.plotted).sum()),
             "Original_scatter_zero_gain_n": int((scatter.baseline.eq("Original pretrain") & ~scatter.plotted).sum()),
             "potency_rows": len(potency), "potency_missing_medians": int(med.isna().sum()),
             "excluded_pair": "BRD4 / HitScreen: unverifiable post-FT molecular mapping; all panels use the same eligible 62-pair universe.",
             "scaffold_rule": "Nonstereochemical atom/bond-specific Bemis-Murcko; no ring scaffold is not counted as a new scaffold.",
             "tie_rule": "Score descending, canonical stereochemical full-molecule SMILES ascending; average ranks for rank changes.",
             "changes_vs_legacy": "Recomputed from exact identity-matched full predictions, using the current tie, scaffold and potency rules; not a pixel-only assembly.",
             "source_sha256": {name: hashlib.sha256((SOURCE/name).read_bytes()).hexdigest() for name in
                               ["figure_ABCD_per_model_source_data.csv", "selected_active_potency_coverage_and_summary.csv", "all_active_molecule_paired_full_ranks.csv.gz"]}}
    (OUT / "source_preparation_QA.json").write_text(json.dumps(facts, indent=2) + "\n")
    print(json.dumps(facts, indent=2), flush=True)


if __name__ == "__main__":
    main()
