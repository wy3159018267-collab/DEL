# DEL manuscript | Training, fine-tuning and Figures 2–6

This directory contains the core scripts for comparing seven compound–protein interaction models before and after fine-tuning on DNA-encoded library (DEL) selections. The **Model guide** below shows how to train a baseline or load one, adapt it to a target, and score compounds. If you already have the analysis tables, go directly to [Manuscript figures](#manuscript-figures).

**What you need to supply.** This is a source archive. The datasets, split definitions, feature databases, checkpoints, model configuration files, and prepared figure inputs are external. Some scripts also import modules from the original analysis workspace. A fresh clone supports source inspection. Training and rendering require the resources listed below.

## Set up the workspace

Run this once in Bash from the repository root. The paths preserve the original directory names.

```bash
export MANUSCRIPT="$PWD/DEL_manuscript"
export MODELS="$MANUSCRIPT/7个模型训练和微调归档"
cd "$MODELS"
python ConPLex/scripts/run_archive_training.py list
```

The last command lists prepared ConPLex datasets and can return an empty list. To find paths that need editing before a run, use `grep -rnE '/share/home/|/share/apps/|#SBATCH' "$MODELS"`. Check Python path constants, shell `cd` commands, interpreter and CUDA paths, log directories, and scheduler options. Make a writable copy of each launcher before adapting it.

Use a separate environment for each model. Match the original model's Python, PyTorch, CUDA and graph-library versions to the checkpoint and hardware. In particular, MMF-DTI uses PyTorch Lightning, DTIAM uses AutoGluon Tabular and LightGBM, and GraphBAN uses DGL. No single pinned environment is included. For plotting, start with NumPy, pandas, SciPy and Matplotlib, then restore the project-specific imports listed below.

### Choose one target first

The six ZINC fine-tuning arrays use the following zero-based order. ColdstartCPI uses a dataset name instead of an array index.

| Index | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| Target | BRD4 | CAIX | sEH | AuroraA | DDR1 | MAPK14 | CK1a | CK1d | PARP2 |

1. Prepare the baseline splits and features, or supply a compatible `cold_v4` checkpoint. Keep the baseline and each target-specific run in separate output directories.
2. Prepare the target training and validation splits. In the ZINC examples, `1to10` means one positive for every ten negatives. The negative source used to fine-tune a model and the library used to evaluate it are separate choices.
3. Select checkpoints using validation results. Score the same held-out compounds with the baseline and adapted models. Retain compound IDs, target, label, score, model, training condition and test library so the predictions can be paired.
4. For Slurm, test one target with `sbatch --array=0 <adapted-launcher.sh>` after replacing the placeholder. When the outputs look correct, submit the launcher with its original `0-8%3` range. The array cap allows up to three concurrent tasks.

## Model guide

Each block starts in the relevant model directory. Replace example paths under `/path/to` with local files. The commands illustrate the interfaces in this archive. The linked launchers record model-specific settings and input checks.

### 1. ColdstartCPI

[Training code](7个模型训练和微调归档/ColdstartCPI/Train/ColdstartCPI/train_hitscreen_singlefold.py) · [Ratio preparation](7个模型训练和微调归档/ColdstartCPI/prepare_all9_del_finetune_ratios.py)

Place datasets under `ColdstartCPI/Datasets/<dataset>/`. For fold 0, the loader reads `warm_start/{train,valid,test}_set0.csv`, `full_pair.csv` and precomputed compound and protein features under `feature/`. Run from the nested training directory because the loader uses relative paths.

```bash
cd "$MODELS/ColdstartCPI/Train/ColdstartCPI"
python train_hitscreen_singlefold.py --dataset HitScreen --fold 0 --output_dir runs/base
python train_hitscreen_singlefold.py --dataset HitScreen_DELFT_BRD4_ratio_1to10 \
  --init_checkpoint runs/base/valid_best_checkpoint.pth --freeze_mode head_only \
  --output_dir runs/BRD4
```

`head_only` is an example. The trainer also supports `none`, `freeze_feature_units` and `lora_head`. For screening, pass `--dataset-dir`, `--checkpoint`, `--output-dir` and `--model-name` to `predict_hitscreen_all9_single.py`. **The ratio preparation script copies validation pairs into a placeholder test split.** Use an independent screen for reported test metrics.

### 2. ConPLex

[Training wrapper](7个模型训练和微调归档/ConPLex/scripts/run_archive_training.py) · [ZINC launcher](7个模型训练和微调归档/ConPLex/run_all9_zincneg_1to10_coldv4_mlp_head_lr5e5_ep10_array.sh)

Create `datasets_hs_conplex/<dataset>/DAVIS/{train,val,test}.csv` with columns `SMILES`, `Target Sequence` and `Label`. For the MLP head, restore `config/hitscreen_cold_v4_pretrain_mlp_head.yaml` and `config/hitscreen_finetune_from_cold_v4_mlp_head.yaml`. Run each check, then remove `--dry-run` to train. Finish pretraining before checking the fine-tuning checkpoint.

```bash
cd "$MODELS/ConPLex"
python scripts/run_archive_training.py pretrain --dataset cold_v4 --architecture mlp_head --dry-run
python scripts/run_archive_training.py finetune \
  --dataset finetune_all9_ZINCneg_1to10/BRD4/ratio_1to10 \
  --checkpoint /path/to/best_model.pt --architecture mlp_head --epochs 10 --lr 5e-5 --dry-run
```

The wrapper records the command in `command.json` under the run directory. The default output root is `archive_runs/`. For the array launcher, set `CONPLEX_ARCHIVE_ROOT` and `CONPLEX_PYTHON` to the local paths.

### 3. DTIAM

[Baseline](7个模型训练和微调归档/DTIAM/code/run_hitscreen_dtiam_pretrain.py) · [Target adaptation](7个模型训练和微调归档/DTIAM/code/finetune_all9_zincneg_1to10_dtiam_frozen_head.py)

Supply `data/hitscreen/cold_v4/features/{compound,protein}_features.pkl` and `data_folds/warm_start/` under the same dataset. Check the feature extractor paths and target CSV root in the adaptation script.

```bash
cd "$MODELS/DTIAM"
python code/run_hitscreen_dtiam_pretrain.py --dataset cold_v4
ft=code/finetune_all9_zincneg_1to10_dtiam_frozen_head.py
python "$ft" --stage extract_missing --targets BRD4 --device cuda
python "$ft" --stage train_predict --targets BRD4 --device cuda
```

The first command trains an AutoGluon baseline. The adaptation step combines features with baseline scores and fits a LightGBM classifier. Inspect the target's validation predictions and metrics under `OUT_DIR` before screening.

### 4. GraphBAN

[Inductive trainer](7个模型训练和微调归档/GraphBAN/inductive_mode/run_model.py) · [Full target workflow](7个模型训练和微调归档/GraphBAN/run_all9_zincneg_1to10_cold_v4_finetune_lr5e6_ep10_array.sh)

Restore `inductive_mode/GraphBAN_DA.yaml` for the `--disable_da` workflow and supply the ESM and ChemBERTa resources. For baseline training, generate a teacher file from the training split, then run the inductive model without `--init_model`. The example follows the launcher defaults of 10 teacher epochs and seed 12.

```bash
cd "$MODELS/GraphBAN"
python inductive_mode/teacher_gae.py --train_path train.csv --seed 12 --epoch 10 --teacher_path teacher.parquet
python inductive_mode/run_model.py --train_path train.csv --val_path val.csv --test_path test.csv \
  --seed 12 --mode inductive --teacher_path teacher.parquet --disable_da --output_dir runs/base \
  --esm_model_path /path/to/esm --chemberta_path /path/to/chemberta
```

For adaptation, run `prepare_all9_zincneg_graphban.py --target BRD4` with Python. Regenerate the teacher from the target training split, change all split paths and the output directory, and add `--init_model /path/to/base.pth --freeze_strategy bcn_mlp --max_epoch 10 --lr 5e-6`. The launcher calls `inductive_mode/predict.py` and then `calculate_screening_metrics.py` with score column `pred` and label column `Y`.

### 5. HitScreen

[Trainer](7个模型训练和微调归档/HitScreen/main_2.py) · [Fine-tuning launcher](7个模型训练和微调归档/HitScreen/run_all9_zincneg_1to10_coldv4_ft_lr2e5_ep10_array.sh)

Supply a **pretrained HitScreen checkpoint**, a folder containing `train.csv` and `val.csv`, and matching molecular and protein embedding databases. The included training entry point restricts trainable parameters even when a checkpoint is missing. Verify that the checkpoint loaded before using a run as a fine-tuned model.

```bash
cd "$MODELS/HitScreen"
python main_2.py --data /path/to/BRD4_ZINC_1to10 --run_name BRD4_ft \
  --smiles_db_path /path/to/smiles.db --protein_db_path /path/to/protein.db \
  --checkpoint_path /path/to/base.pth --pos_neg_ratio 0.1 --finetune_strategy precise_qv \
  --max_epoch 10 --batch_size 32 --lr 2e-5 --dropout 0.5
```

`precise_qv` updates the classifier and query/value projections. `build_all9_zincneg_train_embedding_db.py` prepares the molecular database given its upstream features. The screening launchers require the external `screening_11betaHSD1.py`.

### 6. MMF-DTI

[Baseline](7个模型训练和微调归档/MMF_DTI/run.py) · [Checkpoint trainer](7个模型训练和微调归档/MMF_DTI/run_finetune_from_ckpt.py)

Supply a YAML configuration for each run, the corresponding CSV splits and features, and a Lightning checkpoint for adaptation. The archived array calls `prepare_all9_zincneg_mmf_finetune.py`, which is external. If you have already prepared the files, invoke the trainers directly.

```bash
cd "$MODELS/MMF_DTI"
python run.py -c /path/to/baseline.yaml -s 42
python run_finetune_from_ckpt.py -c /path/to/BRD4.yaml -s 42 --init-ckpt /path/to/base.ckpt
```

The ZINC launcher uses full fine-tuning. Its target configuration should specify 10 epochs and a learning rate of `5e-6`. Use `aggregate_all9_mmf_screen.py` after the prediction files are available.

### 7. PSICHIC

[Trainer](7个模型训练和微调归档/PSICHIC/main.py) · [Fine-tuning launcher](7个模型训练和微调归档/PSICHIC/run_all9_zincneg_1to10_cold_v4_finetune_array.sh)

Provide `train.csv`, `test.csv` and a separate `valid.csv` in the dataset folder. For a classification baseline, supply the model configuration and omit `--trained_model_path`.

```bash
cd "$MODELS/PSICHIC"
python main.py --datafolder /path/to/base_data --config_path /path/to/config.json \
  --result_path result/base --classification_task True --regression_task False \
  --mclassification_task 0 --device cuda:0
```

For adaptation, run `python prepare_all9_zincneg_psichic_finetune.py --targets BRD4`. Set `MODEL_DIR` in the launcher to the directory containing `config.json`, `degree.pt` and `model.pt`. The launcher trains selected output and attention layers for 10 epochs at `5e-5` for sEH, DDR1 and CK1a, and `5e-6` for other targets. Use `screening.py` to score compounds. The launcher's enrichment conversion requires the external `psichic_screening_to_ef.py`.

## Manuscript figures

The figure programs read **prepared analysis tables and structural files**. Running the model trainers alone will not produce all of these inputs. In each script, review `OUT`, `ROOT`, `SOURCE`, `sys.path` and any `public_data_control` references. Several paths are relative to the original project hierarchy. Restore that layout or redirect the paths to local copies before rendering. Use a separate working copy for new renders because the scripts reuse output names.

| Figure | What it shows | Inputs and preparation |
|---|---|---|
| [2](%E5%9B%BE2%20%E4%B8%8D%E5%90%8C%E8%B4%9F%E6%A0%B7%E6%9C%AC%E6%9D%A5%E6%BA%90%E5%92%8C%E6%B5%8B%E8%AF%95%E8%83%8C%E6%99%AF%E4%B8%8B%E7%9A%84DEL%E5%BE%AE%E8%B0%83%E6%94%B6%E7%9B%8A%E5%8F%8A%E5%85%B6%E4%B8%8E%E5%85%AC%E5%85%B1%E6%B4%BB%E6%80%A7%E6%95%B0%E6%8D%AE%E5%BE%AE%E8%B0%83%E7%9A%84%E6%AF%94%E8%BE%83/%E5%9B%BE2.py) | DEL versus public-control gains, negative sources and top-ranked hit overlap | Supply the gain tables, target-union summary, molecule and scaffold details, and `plot_public_del_and_negative_source_combined.py`. `top1_overlap_sources.py` collects existing overlap files. |
| [3](%E5%9B%BE3.%20DeepCoy%E6%9D%A1%E4%BB%B6%E4%B8%8B%E4%B8%8D%E5%90%8C%E9%9D%B6%E7%82%B9%E4%B8%8ECPI%E6%A8%A1%E5%9E%8B%E7%9A%84DEL%E5%BE%AE%E8%B0%83%E6%94%B6%E7%9B%8A/%E5%9B%BE3.py) | DeepCoy gains by target and model, baseline performance and coverage | Restore the quadrant and Recall@1% tables, matched baseline data, reference coverage summaries and the five `plot_*` modules imported from `ANALYSIS_DIR`. `collect_delta_faceted_sources.py` collects existing analysis outputs. |
| [4](%E5%9B%BE4%20DEL%E9%98%B3%E6%80%A7%E9%80%89%E6%8B%A9%E4%BF%A1%E5%8F%B7%E3%80%81%E5%B9%B3%E5%9D%87%E5%BE%AE%E8%B0%83%E6%94%B6%E7%9B%8A%E5%8F%8A%E8%AE%AD%E7%BB%83%E9%98%B3%E6%80%A7%E5%88%86%E5%AD%90%E7%9A%84%E6%9E%84%E5%BB%BA%E5%8D%95%E5%85%83%E7%BB%84%E6%88%90/%E5%9B%BE4.py) | Positive selection signal, mean gain and building-block composition | Place the `<STEM>_signal_detail.csv`, `<STEM>_signal_summary.csv` and `<STEM>_association_source.csv` files beside the script. Use its `STEM` constant. Check the public analysis paths and `BB_SOURCE` or supply the local `<STEM>_BB_source_data.csv`. |
| [5](%E5%9B%BE5.%20DEL%E5%BE%AE%E8%B0%83%E5%AF%B9%E5%A4%96%E9%83%A8%E5%B7%B2%E7%9F%A5%E6%B4%BB%E6%80%A7%E5%88%86%E5%AD%90%E7%9A%84%E9%AA%A8%E6%9E%B6%E8%A6%86%E7%9B%96%E3%80%81%E6%8E%92%E5%BA%8F%E7%BB%84%E6%88%90%E5%8F%8A%E5%85%A5%E9%80%89%E9%9B%86%E5%90%88%E6%B4%BB%E6%80%A7%E6%B0%B4%E5%B9%B3%E7%9A%84%E5%BD%B1%E5%93%8D/%E5%9B%BE5.py) | Scaffold coverage, rank changes and potency | Supply `panels_ABEF_source_data.csv`, `panels_CD_source_data.csv` and `panel_G_source_data.csv` beside the script. To rebuild them, run `python prepare_combined_source_data.py` with the original rankings, potency tables and its external `analyze_*` modules. Rendering imports `plot_activity_rank_reshaping.py`. |
| [6](%E5%9B%BE6%20DEL%E5%BE%AE%E8%B0%83%E5%89%8D%E5%90%8E%E4%B9%9D%E4%B8%AA%E9%9D%B6%E7%82%B9%E7%9A%84%E6%AE%8B%E5%9F%BA%E6%8E%A5%E8%A7%A6%E9%A2%91%E7%8E%87%E5%B7%AE%E5%BC%82%E4%B8%8E%E5%85%B1%E6%99%B6%E9%85%8D%E4%BD%93%E5%8F%A0%E5%90%88/%E5%9B%BE6.py) | Changes in residue contacts and overlays with co-crystal ligands | Run `python A区接触覆盖率.py` with `protein_atoms.csv` and `coordinates.npz`, then `python B区共晶计算.py` with receptor and pose files. Restore `assemble_paired_contact_and_pose_20261111.py` and verify its image paths before assembly. |

Run one figure at a time. This Bash example selects Figure 4. Change `n` to 2, 3, 5 or 6 for another figure.

```bash
n=4
figdir=( "$MANUSCRIPT"/图"$n"* )
( cd "${figdir[0]}" && MPLBACKEND=Agg python "图$n.py" )
```

Figures 2–5 write PDF, SVG, PNG and TIFF files in their figure directories. Figure 6 writes PDF and PNG files under the dated `outputs/` directory defined by `OUT`. Check the preview for missing fonts and clipped labels, then compare the plotted target and model counts against the input tables.
