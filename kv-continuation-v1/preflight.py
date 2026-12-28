"""Model-free, independent tokenizer gate. Run before building the inference instrument."""

import csv, json, tokenizers, unicodedata, sys
from pathlib import Path

assert __debug__
root = Path("/mnt/models/larql-vindexes/gemma-4-e4b-upstream-20260811-q4k.vindex")
tok = tokenizers.Tokenizer.from_file(str(root / "tokenizer.json"))


def enc(text):
    ids = tok.encode(text, add_special_tokens=True).ids
    return ids if ids[:1] == [2] else [2] + ids


def pieces(text):
    return tok.encode(text, add_special_tokens=False).ids


rows = list(csv.DictReader(open("stimuli.tsv"), delimiter="\t"))
assert len(rows) == 16 and tok.token_to_id("<eos>") == 1 and tok.token_to_id("<turn|>") == 106
out = []
groups = {}
errors = []


def check(ok, why):
    if not ok:
        errors.append([key, why])


for row in rows:
    ph, f, r = [row[k] for k in ("phase", "form", "role")]
    key = ph + f + r
    p = row["prompt"]
    ids = enc(p)
    t = int(row["t1_step_id"])
    check(
        p == unicodedata.normalize("NFC", p.strip()) and ids.count(2) == 1 and len(ids) + 3 <= 512,
        "prompt",
    )
    i = j = 0
    target = []
    if r != "N":
        s = " " + row["subject"]
        answer = " " + row["native_expected"]
        left, right = p.split(s)
        a, b, c = enc(left), pieces(s), pieces(right)
        i, j = len(a), len(a) + len(b)
        check(b == list(map(int, row["subject_ids"].split())), ["subject", b])
        check(a + b + c == ids and i < j < len(ids), ["boundary", a, b, c, ids])
        check(groups.setdefault((ph, f), (a, c, i, j)) == (a, c, i, j), "positions")
        target = list(map(int, row["native_ids"].split()))
        check(
            pieces(answer) == target and enc(p + answer) == ids + target,
            ["answer", pieces(answer), enc(p + answer)],
        )
        check(
            (r == "U" and len(target) == 1 and t != target[0])
            or (r != "U" and len(target) == 2 and target[0] == t),
            "target",
        )
    check(enc(p + (" New" if ph == "D" else " San")) == ids + [t], "first")
    out.append(dict(phase=ph, form=f, role=r, prompt=p, ids=ids, i=i, j=j, target=target, t=t))
print(
    "tokenizers",
    tokenizers.__version__,
    "rows",
    len(rows),
    "positions",
    [sum(len(x["ids"]) for x in out if x["phase"] == ph) for ph in "DQ"],
    "errors",
    errors,
)
if errors:
    sys.exit(2)
Path("inputs.json").write_text(json.dumps(out, indent=2) + "\n")
