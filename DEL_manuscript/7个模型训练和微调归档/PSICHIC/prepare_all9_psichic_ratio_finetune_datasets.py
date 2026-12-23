import os

import pandas as pd


BASE = "/share/home/u25511/wangyan"
HITSCREEN_FT = os.path.join(BASE, "HitScreen", "data", "finetune_DEL_samples_filtered")
PSICHIC_DATA = os.path.join(BASE, "PSICHIC", "dataset")


TARGET_SOURCES = {
    "AuroraA": "AuroraA",
    "BRD4": "BDR4",
    "CAIX": "CAIX",
    "CK1a": "CK1a",
    "CK1d": "CK1δ",
    "DDR1": "DDR1",
    "MAPK14": "MAPK14",
    "PARP2": "PARP2",
    "sEH": "sEH",
}

RATIOS = {
    "1to1": 1,
    "1to5": 5,
    "1to10": 10,
}


def convert(df: pd.DataFrame, path: str) -> pd.DataFrame:
    required = ["ID", "SMILES", "Y", "Protein", "target_cluster"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")
    return df[required].rename(
        columns={"SMILES": "Ligand", "Y": "classification_label"}
    )


def sample_train(df: pd.DataFrame, neg_per_pos: int, seed: int) -> pd.DataFrame:
    positives = df[df["Y"] == 1]
    negatives = df[df["Y"] == 0]
    needed_negatives = neg_per_pos * len(positives)
    if len(negatives) < needed_negatives:
        sampled_negatives = negatives
    else:
        sampled_negatives = negatives.sample(n=needed_negatives, random_state=seed)
    out = pd.concat([positives, sampled_negatives], ignore_index=True)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def link_if_present(src: str, dst: str) -> None:
    if not os.path.exists(src):
        return
    if os.path.lexists(dst):
        return
    rel_src = os.path.relpath(src, start=os.path.dirname(dst))
    os.symlink(rel_src, dst)


def main() -> None:
    rows = []
    for target, source_dir_name in TARGET_SOURCES.items():
        source_dir = os.path.join(HITSCREEN_FT, source_dir_name)
        train_path = os.path.join(source_dir, "train.csv")
        valid_path = os.path.join(source_dir, "val.csv")

        train = pd.read_csv(train_path)
        valid = pd.read_csv(valid_path)

        base_target_dir = os.path.join(PSICHIC_DATA, f"{target}_DEL_finetune")
        base_protein = os.path.join(base_target_dir, "protein.pt")
        base_ligand = os.path.join(base_target_dir, "ligand.pt")

        for ratio_name, neg_per_pos in RATIOS.items():
            sampled_train = sample_train(
                train,
                neg_per_pos=neg_per_pos,
                seed=20260707 + neg_per_pos,
            )
            out_dir = os.path.join(
                PSICHIC_DATA,
                f"{target}_DEL_finetune_ratio_{ratio_name}",
            )
            os.makedirs(out_dir, exist_ok=True)

            train_out = convert(sampled_train, train_path)
            valid_out = convert(valid, valid_path)
            train_out.to_csv(os.path.join(out_dir, "train.csv"), index=False)
            valid_out.to_csv(os.path.join(out_dir, "valid.csv"), index=False)
            valid_out.to_csv(os.path.join(out_dir, "test.csv"), index=False)

            link_if_present(base_protein, os.path.join(out_dir, "protein.pt"))
            link_if_present(base_ligand, os.path.join(out_dir, "ligand.pt"))

            counts = train_out["classification_label"].value_counts().sort_index().to_dict()
            valid_counts = valid_out["classification_label"].value_counts().sort_index().to_dict()
            rows.append(
                {
                    "target": target,
                    "ratio": ratio_name,
                    "source_train": train_path,
                    "source_valid": valid_path,
                    "out_dir": out_dir,
                    "train_rows": len(train_out),
                    "train_negatives": int(counts.get(0, 0)),
                    "train_positives": int(counts.get(1, 0)),
                    "valid_rows": len(valid_out),
                    "valid_negatives": int(valid_counts.get(0, 0)),
                    "valid_positives": int(valid_counts.get(1, 0)),
                }
            )
            print(
                f"{target} {ratio_name}: train={len(train_out)} labels={counts}; "
                f"valid={len(valid_out)} labels={valid_counts}; out={out_dir}"
            )

    summary = pd.DataFrame(rows)
    summary_path = os.path.join(PSICHIC_DATA, "psichic_all9_ratio_finetune_summary.csv")
    summary.to_csv(summary_path, index=False)
    print(f"summary saved={summary_path}")


if __name__ == "__main__":
    main()
