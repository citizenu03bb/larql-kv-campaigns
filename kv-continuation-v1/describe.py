"""Descriptive readout after STOP_T1. Reads only saved evidence and vocabulary."""
import csv
import json
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
data=json.loads(Path('D/verified.json').read_text())
assert data['verdict']=='STOP_T1' and data['calls']==6 and data['decodes']==0
tok=Tokenizer.from_file('/mnt/models/larql-vindexes/gemma-4-e4b-upstream-20260811-q4k.vindex/tokenizer.json')
rows=json.loads(Path('inputs.json').read_text())
with open('native.tsv','x',encoding='utf-8',newline='') as out:
    table=csv.writer(out,delimiter='\t',lineterminator='\n')
    table.writerow(['name','prompt','positions','rank_New','gap_New','pass','top3_ids','top3_pieces','top3_logits'])
    for row in rows:
        key='01_'+row['form']+'_'+row['role']
        if row['phase']!='D' or key not in data['scores']:
            continue
        z=np.fromfile('D/'+key+'.f32',dtype='<f4').astype(np.float64)
        ids=np.argsort(-z,kind='stable')[:3].tolist()
        s=data['scores'][key]
        assert s['top']==ids[0]
        t=row['t']
        rank=int((z>z[t]).sum())+1
        gap=z[t]-z[next(i for i in ids if i!=t)]
        assert rank==s['targets']['t1']['rank'] and gap==s['targets']['t1']['gap']
        table.writerow([key,row['prompt'],len(row['ids']),rank,gap,gap>=.10,
                        ' '.join(map(str,ids)),' '.join(tok.id_to_token(i) for i in ids),
                        ' '.join(map(str,z[ids].tolist()))])
