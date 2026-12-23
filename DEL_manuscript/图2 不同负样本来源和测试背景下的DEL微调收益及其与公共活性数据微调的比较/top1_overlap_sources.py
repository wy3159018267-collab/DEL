#!/usr/bin/env python3
"""Archive sources for the two target/model molecule and scaffold overlap plots."""
import csv
import hashlib
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parents[1] / 'public_data_control'
SOURCE = BASE / 'DEL_vs_public_top1_active_hit_analysis'
BUNDLE = ROOT / 'top1_overlap_sources'
STEM = 'All7_models_all9_targets_DeepCoyFT_vs_PublicControlFT'


def main():
    rows = []

    def copy(source, destination, role):
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if hashlib.sha256(destination.read_bytes()).hexdigest() != digest:
                raise FileExistsError(f'Existing file differs; not replacing: {destination}')
        else:
            shutil.copy2(source, destination)
        rows.append({'role': role, 'original_path': str(source.resolve()),
                     'local_path': str(destination.relative_to(ROOT)),
                     'bytes': source.stat().st_size, 'sha256': digest})

    for suffix, role in [
        ('_target_model_overlap_counts.csv', 'direct_plot_input'),
        ('_top1_active_overlap_scaffold_summary.csv', 'upstream_set_statistics'),
        ('_top1_active_overlap_scaffold_molecule_detail.csv', 'selected_molecule_membership_detail'),
        ('_top1_active_overlap_scaffold_scaffold_detail.csv', 'selected_scaffold_membership_detail'),
        ('_top1_active_overlap_scaffold_missing.csv', 'upstream_missing_pair_audit'),
        ('_overlap_nonoverlap_counts_target_union_summary.csv', 'related_target_union_summary'),
    ]:
        name = STEM + suffix
        copy(SOURCE / name, BUNDLE / 'data' / name, role)
    for name in ['analyze_all7_all9_deepcoyft_vs_publicft_overlap_scaffold.py',
                 'analyze_all7_all9_public_deepcoyft_scaffold_novelty.py',
                 'analyze_all9_graphban_public_deepcoyft_scaffold_novelty.py']:
        copy(BASE / name, BUNDLE / 'upstream_code' / name, 'unmodified_original_code')
    for entity in ['molecule', 'scaffold']:
        name = STEM + '_target_model_overlap_counts_' + entity
        copy(SOURCE / (name + '.png'), ROOT / (name + '.png'), 'original_reference_figure')
        copy(SOURCE / (name + '.svg'), BUNDLE / 'reference_vectors' / (name + '.svg'), 'original_reference_vector')
    copy(SOURCE / 'All7_models_all9_targets_DeepCoyTest_recall1_metrics.csv',
         BUNDLE / 'data' / 'All7_models_all9_targets_DeepCoyTest_recall1_metrics.csv',
         'upstream_prediction_source_index')
    with (BUNDLE / 'source_manifest.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['role', 'original_path', 'local_path', 'bytes', 'sha256'])
        writer.writeheader()
        writer.writerows(rows)
    with (BUNDLE / 'figure_code_data_index.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['figure', 'entity', 'runnable_entry', 'original_code',
                                                   'original_plot_function', 'direct_data', 'membership_detail'])
        writer.writeheader()
        for entity in ['molecule', 'scaffold']:
            writer.writerow({'figure': STEM + '_target_model_overlap_counts_' + entity + '.png',
                             'entity': entity, 'runnable_entry': 'plot_top1_overlap_molecule_scaffold.py',
                             'original_code': 'top1_overlap_sources/upstream_code/analyze_all7_all9_deepcoyft_vs_publicft_overlap_scaffold.py',
                             'original_plot_function': 'plot_target_model_counts',
                             'direct_data': 'top1_overlap_sources/data/' + STEM + '_target_model_overlap_counts.csv',
                             'membership_detail': 'top1_overlap_sources/data/' + STEM + '_top1_active_overlap_scaffold_' + entity + '_detail.csv'})
    print(f'Copied/verified {len(rows)} source files; no different existing file overwritten.', flush=True)


if __name__ == '__main__':
    main()
