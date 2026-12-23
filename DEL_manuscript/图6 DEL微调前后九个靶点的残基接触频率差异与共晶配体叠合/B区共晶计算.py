from pathlib import Path
import csv
import copy
import json

import numpy as np
from rdkit import Chem
from scipy.spatial.distance import cdist


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'outputs/图7_七模型Glide最优三方叠合_2026-11-05'
OUT = ROOT / 'outputs/九靶点各一组_DEL接近共晶_2026-11-11'


def ligand_positions(path):
    molecule = Chem.MolFromMolBlock(path.read_text(), sanitize=False, removeHs=False)
    if molecule is None:
        raise ValueError(f'Unreadable ligand: {path}')
    atoms = [atom.GetIdx() for atom in molecule.GetAtoms() if atom.GetAtomicNum() > 1]
    return molecule.GetConformer().GetPositions()[atoms]


def receptor_positions(path):
    records = [line for line in path.read_text().splitlines()
               if line.startswith('ATOM') and line[76:78].strip().upper() not in ('H', 'D')]
    positions = np.array([[float(line[offset:offset+8]) for offset in (30, 38, 46)]
                          for line in records])
    residues = np.array([f'{line[21].strip()}:{line[22:26].strip()}:{line[17:20].strip()}'
                         for line in records])
    return positions, residues


def compare_occupancy(first, second):
    distances = cdist(first, second)
    forward = distances.min(axis=1)
    reverse = distances.min(axis=0)
    overlap = (np.mean(forward <= 2.0) + np.mean(reverse <= 2.0)) / 2
    mean_distance = (forward.mean() + reverse.mean()) / 2
    return float(overlap), float(mean_distance)


def jaccard(first, second):
    return len(first & second) / len(first | second) if first or second else 1.0


def compare_case(case):
    row = dict(target=case['title'], model=case['model'], jobid=case['jobid'],
               pdb=case['pdb'], eligible=False, selected=False)
    cold, delta = case['selected']['Before'], case['selected']['After']
    if not cold or not delta:
        row['status'] = 'Missing scored Cold or DEL pose'
        return row
    folder = SOURCE / 'renders' / case['jobid']
    before = ligand_positions(folder / 'Before.sdf')
    after = ligand_positions(folder / 'After.sdf')
    reference = ligand_positions(folder / 'Reference.sdf')
    protein, residues = receptor_positions(folder / 'receptor.pdb')
    cold_contacts, del_contacts, crystal_contacts = [
        set(residues[cdist(protein, ligand).min(axis=1) <= 4.0])
        for ligand in (before, after, reference)
    ]
    before_overlap, before_distance = compare_occupancy(before, reference)
    after_overlap, after_distance = compare_occupancy(after, reference)
    pair_overlap, _ = compare_occupancy(before, after)
    pair_jaccard = jaccard(cold_contacts, del_contacts)
    before_jaccard = jaccard(cold_contacts, crystal_contacts)
    after_jaccard = jaccard(del_contacts, crystal_contacts)
    row.update(
        status='Same molecule and pose' if case['same_best_molecule'] else 'Scored pose pair',
        eligible=not case['same_best_molecule'],
        Cold_id=cold['molecule_id'], DEL_id=delta['molecule_id'],
        Cold_Glide=cold['score'], DEL_Glide=delta['score'],
        Cold_n=case['summary']['Before_available_n'], DEL_n=case['summary']['After_available_n'],
        Cold_reference_overlap=before_overlap, DEL_reference_overlap=after_overlap,
        overlap_gain=after_overlap - before_overlap,
        Cold_reference_mean_distance_A=before_distance, DEL_reference_mean_distance_A=after_distance,
        distance_reduction_A=before_distance - after_distance,
        Cold_reference_contact_jaccard=before_jaccard, DEL_reference_contact_jaccard=after_jaccard,
        contact_jaccard_gain=after_jaccard - before_jaccard,
        contact_jaccard=pair_jaccard, spatial_overlap_2A=pair_overlap,
        display_difference_score=0.6 * (1 - pair_jaccard) + 0.4 * (1 - pair_overlap),
        Cold_only_residues=';'.join(sorted(cold_contacts - del_contacts)),
        DEL_only_residues=';'.join(sorted(del_contacts - cold_contacts)),
        common_residues=';'.join(sorted(cold_contacts & del_contacts)),
    )
    return row


def main():
    cases = json.loads((SOURCE / 'protocol.json').read_text(encoding='utf-8'))['cases']
    rows = [compare_case(case) for case in cases]
    assert len(rows) == 63
    OUT.mkdir(exist_ok=True)
    selected = []
    for target in dict.fromkeys(row['target'] for row in rows):
        pool = [row for row in rows if row['target'] == target and row['eligible']]
        for row in pool:
            row['spatial_improvement'] = row['overlap_gain'] > 1e-9 and row['distance_reduction_A'] > 1e-9
            row['all_three_improved'] = row['spatial_improvement'] and row['contact_jaccard_gain'] > 1e-9
        qualifying = [row for row in pool if row['all_three_improved']]
        spatial_only = [row for row in pool if row['spatial_improvement']]
        if not qualifying and not spatial_only:
            raise ValueError(f'{target} has no pair improving both spatial metrics')
        winner = min(qualifying or spatial_only,
                     key=lambda row: (-row['display_difference_score'], -row['overlap_gain'], row['model']))
        winner['selected'] = True
        winner['selection_tier'] = 'All three metrics improved' if qualifying else 'Spatial improvement only'
        case = copy.deepcopy(next(case for case in cases if case['jobid'] == winner['jobid']
                                 and case['model'] == winner['model']))
        case['display_metrics'] = winner
        selected.append(case)
    assert len(selected) == 9
    (OUT / 'selected_protocol.json').write_text(json.dumps(dict(cases=selected,
        selection='Prioritize higher 2 A crystal coverage, lower mean nearest-atom distance, and higher crystal contact Jaccard. Among qualifying pairs select the highest previous display-difference score. When no pair improves all three, select the highest-contrast pair with both spatial measures improved, explicitly marked.'),
        ensure_ascii=False, indent=2), encoding='utf-8')
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with (OUT / '63组共晶接近度审计.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with (OUT / '九靶点入选分子与共晶比较.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(case['display_metrics'] for case in selected)
    for case in selected:
        row = case['display_metrics']
        print(f"{row['target']:11} {row['model']:13} diff={row['display_difference_score']:.3f}  "
              f"overlap={row['Cold_reference_overlap']:.3f}->{row['DEL_reference_overlap']:.3f}  "
              f"d={row['Cold_reference_mean_distance_A']:.2f}->{row['DEL_reference_mean_distance_A']:.2f}  "
              f"J={row['Cold_reference_contact_jaccard']:.3f}->{row['DEL_reference_contact_jaccard']:.3f}  "
              f"{row['selection_tier']}")


if __name__ == '__main__':
    main()
