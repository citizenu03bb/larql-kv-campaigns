"""Partial mass of disjoint token prefixes. Free text must match independently."""
import json,re,math
from pathlib import Path
from tokenizers import Tokenizer
import numpy as np
assert __debug__
tok=Tokenizer.from_file(str(Path(Path("model.sha256").read_text().split()[1]).parent/"tokenizer.json"))
def decode(seq):return tok.decode(seq,skip_special_tokens=False)
def enc(s):return tok.encode(s,add_special_tokens=False).ids
def labels(river,codes,initial):
 return {"P":[["United Kingdom","UK","U.K.","Great Britain","Scotland"],["United States","USA","US","U.S.","U.S.A."]],"R":river,"H":codes,"N":initial}
arch=labels([["River Clyde","Clyde"],["Charles River","River Charles"]],[["GLA"],["BOS"]],[["G"],["B"]])
def match(text,aliases):
 for a in sorted(aliases,key=len,reverse=True):
  m=re.match(r"""^[\s"'‘’“”*]*(?:the )?"""+re.escape(a)+r"(?!\w)",text)
  if m:return m.end()
 return None
def paths(seq,aliases):
 # Disjoint by construction. A shortcut can finish but never extend an earlier answer.
 out=set()
 for i,t in enumerate(seq):
  base=seq[:i]; pre=decode(base)
  for a in aliases:
   for s in (" "+a,a):
    if s.startswith(pre) and len(s)>len(pre):
     ids=enc(s[len(pre):])
     if len(ids)==1 and decode(base+ids)==s:out.add(tuple(base+ids))
  if match(decode(base+[t]),aliases):
   out.add(tuple(base+[t]));break
 return sorted(x for x in out if all(x[:k] not in out for k in range(1,len(x))))
def score(src,j,aliases):
 seq=j["seq"]; raw=decode(seq); end=match(raw,aliases)
 ps=paths(seq,aliases); mass=0.; weight=1.; details=[]
 for i,t in enumerate(seq):
  z=np.fromfile(src/f"{j['name']}_{len(j['ids'])-1+i}.f32","<f4").astype(float)
  assert len(z)==262144 and np.isfinite(z).all() and int(z.argmax())==t
  p=np.exp(z-z.max());p/=p.sum()
  for x in ps:
   if len(x)==i+1:
    assert list(x[:-1])==seq[:i]
    v=float(weight*p[x[-1]]);mass+=v;details.append([list(x),decode(list(x)),v])
  weight*=p[t]
 assert 0<=mass<=1.000000001
 boundary=end is not None and (end<len(raw) or seq[-1] in (1,106))
 return dict(text=raw,free=boundary,mass=mass,ok=boundary and mass>=1/(1+math.exp(-.25)),paths=details)
