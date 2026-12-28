"""Small public-facing view of checked, local prompt-level data."""
from pathlib import Path
import json
from tokenizers import Tokenizer
def read(name):return json.loads(Path(name+'.json').read_text())
bank={r['form']+'_'+r['role']:r for r in read('inputs')}
data=read('verified')['scores']
dec=read('decision')
tok=Tokenizer.from_file('/mnt/models/larql-vindexes/gemma-4-e4b-upstream-20260811-q4k.vindex/tokenizer.json')
def token(i):return tok.id_to_token(i).replace('▁',' ').strip() or '␣'
def subject(r):return tok.decode(r['ids'][r['i']:r['j']]).strip()
out={}
for f,rows in dec['forms'].items():
    first=bank[f+'_A']
    names={r:subject(bank[f+'_'+r]) for r in 'ABC'}
    answers={row['target'][1]:index+1 for index,row in enumerate(bank[f+'_'+r] for r in 'ABC') if len(row['target'])>1}
    item=dict(names=names,cue=token(first['t']),prompt=first['prompt'].replace(names['A'],'[sujet]'))
    for family in 'XLT':
        if family not in rows:continue
        row=rows[family]
        cells={}
        for i in 'ABC':
            for j in 'ABC':
                pair=i+j
                z=data[f+'_'+('' if i==j else family)+pair]
                m=z['targets']['B']['logit']-z['targets']['A']['logit']
                cells[pair]=[token(z['top']),round(z['lead'],4),round(m,4),answers.get(z['top'],0),pair in row['violations']]
        verdict='Aucune bascule bidirectionnelle qualifiée'
        if not row['eligible']:verdict='Référence conditionnelle insuffisante'
        if row['raw']:verdict='La réponse suit '+('les lignes' if row['raw']=='first' else 'les colonnes')
        if row['violations']:verdict+=' · Veto des témoins '+', '.join(row['violations'])
        if row['strict']:verdict+=' · Dominance stricte'
        elif row['specific']:verdict+=' · Transfert spécifique sans dominance stricte'
        item[family]=dict(cells=cells,note=verdict)
    out[f]=item
print(json.dumps(out,ensure_ascii=False,separators=(',',':')))
