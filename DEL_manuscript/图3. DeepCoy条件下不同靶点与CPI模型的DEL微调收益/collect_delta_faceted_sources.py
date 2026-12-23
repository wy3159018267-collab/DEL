#!/usr/bin/env python3
"""Collect original sources for the two archived delta target-faceted dotplots."""
import csv
import hashlib
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[2]
BASE = ROOT.parents[1] / 'public_data_control'
SOURCE = BASE / 'finetune_effectiveness_quadrant_plots'
BUNDLE = ROOT / 'delta_faceted_sources'
MATCHED = 'DeepCoyFT_vs_Cold_matched_baseline_vs_gain_target_mean'


def main():
    rows = []

    def copy(source, destination, role):
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if hashlib.sha256(destination.read_bytes()).hexdigest() != digest:
                raise FileExistsError(f'Existing file differs; not overwriting: {destination}')
        else:
            shutil.copy2(source, destination)
        rows.append({'role': role, 'original_path': str(source.resolve()),
                     'local_path': str(destination.relative_to(ROOT)), 'bytes': source.stat().st_size,
                     'sha256': digest})

    for filename in ['DeepCoyFT_vs_Cold_quadrant_values.csv',
                     'DeepCoyFT_vs_Cold_gain_dotmatrix_by_testset_source_data.csv',
                     'DeepCoyFT_vs_Cold_quadrant_model_testset_summary.csv']:
        copy(SOURCE / filename, BUNDLE / 'data' / filename, 'archived_plot_input')
    for suffix in ['_state_metrics.csv', '_legacy_comparison_audit.csv', '_source_manifest.csv',
                   '_source_repairs.csv']:
        name = MATCHED + suffix
        copy(SOURCE / name, BUNDLE / 'baseline_audit_reference' / name,
             'later_matched_baseline_audit_not_used_to_change_requested_figures')
    for name in ['plot_finetune_gain_dotmatrices_by_testset.py', 'plot_matched_cold_baseline_vs_del_gain.py']:
        copy(BASE / name, BUNDLE / 'upstream_code' / name, 'unmodified_original_code')
    missing = []
    with (SOURCE / (MATCHED + '_source_manifest.csv')).open(newline='') as stream:
        for row in csv.DictReader(stream):
            relative = Path(row['source_table'])
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError(f'Expected workspace-relative source: {relative}')
            source = WORKSPACE / relative
            if source.is_file():
                copy(source, BUNDLE / 'upstream_metric_tables' / relative,
                     'metric_table_supporting_later_baseline_audit')
            else:
                missing.append({'source_path': str(source), 'role': 'later_baseline_audit_input',
                                'status': 'not_available_at_recorded_path'})
    for metric in ['AUPRC', 'EF1']:
        stem = f'DeepCoyFT_vs_Cold_delta_{metric}_target_faceted_dotplot'
        copy(SOURCE / (stem + '.png'), ROOT / (stem + '.png'), 'original_reference_figure')
        for ext in ['pdf', 'svg']:
            copy(SOURCE / (stem + '.' + ext), BUNDLE / 'reference_vectors' / (stem + '.' + ext),
                 'original_reference_vector')
    with (BUNDLE / 'source_manifest.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['role', 'original_path', 'local_path', 'bytes', 'sha256'])
        writer.writeheader()
        writer.writerows(rows)
    with (BUNDLE / 'unavailable_upstream_sources.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['source_path', 'role', 'status'])
        writer.writeheader()
        writer.writerows(missing)
    with (BUNDLE / 'figure_code_data_index.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['figure', 'original_code', 'original_function', 'runnable_entry',
                                                   'direct_data', 'plotted_column', 'delta_definition'])
        writer.writeheader()
        for metric, column in [('AUPRC', 'AUPRC'), ('EF1', 'EF1%')]:
            writer.writerow({'figure': f'DeepCoyFT_vs_Cold_delta_{metric}_target_faceted_dotplot.png',
                             'original_code': 'delta_faceted_sources/upstream_code/plot_finetune_gain_dotmatrices_by_testset.py',
                             'original_function': 'plot_target_facets',
                             'runnable_entry': 'plot_delta_target_facets.py',
                             'direct_data': 'delta_faceted_sources/data/DeepCoyFT_vs_Cold_quadrant_values.csv',
                             'plotted_column': 'delta_' + column, 'delta_definition': f'ft_{column} - cold_{column}'})
    print(f'Copied/verified {len(rows)} source files; unavailable optional upstream tables: {len(missing)}', flush=True)


if __name__ == '__main__':
    main()
