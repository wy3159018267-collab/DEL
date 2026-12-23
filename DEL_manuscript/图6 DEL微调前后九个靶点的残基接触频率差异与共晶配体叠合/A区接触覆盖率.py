"""Residue-level OR contacts and real atom landmarks from the same selection unions."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import sparse

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'residue_regions_with_points';OUT.mkdir(exist_ok=True)
SITES=['BRD4-BD2_5UEZ_A','CAIX_3IAI_A','sEH_4C4Z_B','AuroraA_3MYG_A','DDR1_4BKJ_B','MAPK14_3FMK_A','PARP2_4ZZX_B','CK1alpha_6GZD_A','CK1delta_6RCH_A']

def main():
    audit=[]
    for rec in SITES:
        src=ROOT/rec;dest=OUT/rec;dest.mkdir(exist_ok=True)
        atoms=pd.read_csv(src/'protein_atoms.csv');crd=np.load(src/'coordinates.npz')
        ids=[str(v) for v in crd['molecule_ids']];lookup={v:i for i,v in enumerate(ids)}
        matrix=sparse.load_npz(src/'molecule_protein_atom_contacts.npz').tocsr()
        groups=json.loads((src/'group_molecules.json').read_text());af=np.load(src/'group_contact_frequencies.npz')
        residues=list(dict.fromkeys(atoms.residue));columns={r:np.flatnonzero(atoms.residue.to_numpy()==r) for r in residues}
        # OR over atoms: each molecule can contribute only one contact to a residue.
        contact=np.column_stack([np.asarray(matrix[:,columns[r]].getnnz(axis=1)>0).ravel() for r in residues])
        records=[];union=None
        for scope,sets in groups.items():
            idx={g:np.array([lookup[v] for v in sets[g]],dtype=int) for g in ['Before','After']}
            if not len(idx['Before']) or not len(idx['After']):continue
            bf=contact[idx['Before']].mean(axis=0);aft=contact[idx['After']].mean(axis=0)
            for k,r in enumerate(residues):
                if bf[k]==0 and aft[k]==0:continue
                records.append({'scope':scope,'residue':r,'before_available_n':len(idx['Before']),
                    'after_available_n':len(idx['After']),'before_contact_n':int(contact[idx['Before'],k].sum()),
                    'after_contact_n':int(contact[idx['After'],k].sum()),'before_fraction':float(bf[k]),
                    'after_fraction':float(aft[k]),'delta_pp':float(100*(aft[k]-bf[k]))})
            if scope=='Union':union=(bf,aft)
            # Check unchanged atom-level normalization against the existing source arrays.
            for g in ['Before','After']:
                np.testing.assert_allclose(np.asarray(matrix[idx[g]].mean(axis=0)).ravel(),af[scope+'_'+g],atol=1e-12)
        df=pd.DataFrame(records);df.to_csv(dest/'residue_contact_differences.csv',index=False,encoding='utf-8-sig')
        ud=df[df.scope=='Union'].copy();ud['abs_delta']=ud.delta_pp.abs()
        atom_delta=100*(af['Union_After']-af['Union_Before']);landmarks=[]
        for _,r in ud.sort_values(['abs_delta','residue'],ascending=[False,True]).iterrows():
            if abs(r.delta_pp)<1e-10:continue
            eligible=[j for j in columns[r.residue] if atoms.iloc[j].atomic_number>1 and atom_delta[j]*r.delta_pp>0]
            if not eligible:continue
            j=max(eligible,key=lambda j:abs(atom_delta[j]));a=atoms.iloc[j]
            landmarks.append({'rank':len(landmarks)+1,'residue':r.residue,'residue_delta_pp':float(r.delta_pp),
                'protein_atom_index':int(j),'atom_name':a.atom_name,'atom_delta_pp':float(atom_delta[j]),
                'x':float(a.x),'y':float(a.y),'z':float(a.z),
                'selection':'Top absolute residue differences, one original heavy-atom coordinate per residue; atom and residue differences must share sign'})
            np.testing.assert_allclose([a.x,a.y,a.z],crd['protein_coordinates'][j],atol=1e-6)
            if len(landmarks)==3:break
        assert len(landmarks)==3
        pd.DataFrame(landmarks).to_csv(dest/'landmark_atoms.csv',index=False,encoding='utf-8-sig')
        (dest/'landmarks.json').write_text(json.dumps(landmarks,indent=2),encoding='utf-8')
        d={'receptor':rec,'before_available_n':int(ud.iloc[0].before_available_n),
            'after_available_n':int(ud.iloc[0].after_available_n),'mapped_residues':len(ud),
            'residue_delta_range_pp':[float(ud.delta_pp.min()),float(ud.delta_pp.max())],
            'atom_frequencies_reproduced':True,'landmark_positions_validated':True,
            'definition':'Per-group union across recorded CPI models, molecule IDs deduplicated. A residue contact is OR across its atom contacts, not the mean atom frequency.',
            'landmarks':landmarks}
        (dest/'statistics.json').write_text(json.dumps(d,indent=2),encoding='utf-8');audit.append(d)
        print(rec,'residue range',d['residue_delta_range_pp'],flush=True)
    maximum=max(max(abs(v) for v in x['residue_delta_range_pp']) for x in audit)
    scale=max(35,int(np.ceil(maximum/5)*5))
    (OUT/'analysis_definition.json').write_text(json.dumps({'targets':audit,'shared_scale_pp':[-scale,scale],
        'color_power_gamma':0.5,'original_cohorts_unchanged':True,'comparison':'DEL FT - cold_v4',
        'all_landmarks_real_protein_atoms':True},indent=2),encoding='utf-8')
    print('COMMON SCALE',scale,flush=True)

if __name__=='__main__':main()
