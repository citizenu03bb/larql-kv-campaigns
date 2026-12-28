from pathlib import Path
import json
from tokenizers import Tokenizer

tok = Tokenizer.from_file(
    "/mnt/models/larql-vindexes/gemma-4-e4b-upstream-20260811-q4k.vindex/tokenizer.json"
)


def e(s):
    return tok.encode(s, add_special_tokens=False).ids


rows = json.loads(Path("../kv-continuation-v2/inputs.json").read_text())
for form, left, right, subjects, cue, ends in [
    (
        "G1",
        "The city of",
        " is in the",
        ["London", "Chicago", "Dubai"],
        "United",
        ["Kingdom", "States", "Arab Emirates"],
    ),
    (
        "H1",
        "The U.S. state whose capital is",
        " is",
        ["Columbia", "Pierre", "Atlanta"],
        "South",
        ["Carolina", "Dakota", None],
    ),
]:
    for k, sub, end in zip("ABC", subjects, ends):
        (t,) = e(" " + cue)
        i = len(e(left)) + 1
        j = i + len(e(" " + sub))
        text = left + " " + sub + right
        ids = [2] + e(text)
        assert ids == [2] + e(left) + e(" " + sub) + e(right)
        target = []
        if end:
            target = [t] + e(" " + end)
            assert ids + target == [2] + e(text + " " + cue + " " + end)
            assert len(target) == 2 or k == "C"
        rows.append(
            dict(phase="run", form=form, role=k, prompt=text, ids=ids, i=i, j=j, t=t, target=target)
        )
bank = {r["form"] + "_" + r["role"]: r for r in rows}
assert len(rows) == len(bank) == 32
plan = []
for f in ("D1", "D2", "Q1", "Q2", "R1", "R2", "S1", "S2", "G1", "H1"):
    new = f[0] in "GH"
    roles = "ABCU" if f + "_U" in bank else "ABC"
    row = bank[f + "_A"]
    n = len(row["ids"])
    for k in roles:
        r = bank[f + "_" + k]
        i, j = r["i"], r["j"]
        assert (
            row["ids"][:i] == r["ids"][:i]
            and row["ids"][j:] == r["ids"][j:]
            and (row["i"], row["j"]) == (i, j)
        )
        plan.append(dict(op="prefill" if new else "import", form=f, role=k, name=f + "_" + k))

    def step(tag, base, donors=None, offset=0):
        use = tag.startswith("I") or tag in ("sham", "full")
        plan.append(
            dict(
                op="step",
                name=f + "_" + tag,
                form=f,
                base=f + "_" + base,
                s=f + "_" + donors[0] if donors else None,
                p=f + "_" + donors[1] if donors else None,
                cut=n if use and donors else None,
                split=12 if use and donors else None,
                pos=n + offset,
                token=None if new or offset else row["t"],
            )
        )

    if new:
        for k in roles:
            step(k + k, k)
        step("sham", "A", "AA")
    elif f[1] == "1":
        step("sham", "A", "AA")
        step("full", "A", "BB")
    for ch in "IX" if new else "I":
        for arm in ["BA", "AB", "CA", "AC", "CB", "BC"] + (
            ["UA", "AU", "UB", "BU"] if "U" in roles else []
        ):
            base = arm[1] if arm[1] in "AB" else arm[0]
            step(ch + arm, base, arm)
    if new:
        for arm in ["AA", "BB", "IBA", "IAB"]:
            step(arm + "_t3", arm, offset=1)
            step(arm + "_t4", arm + "_t3", offset=2)
from collections import Counter

print(Counter(q["op"] for q in plan), sum(len(r["ids"]) for r in rows[26:]))
assert len(set(q["name"] for q in plan)) == len(plan) == 144
for name, data in [("inputs", rows), ("plan", plan)]:
    Path(name + ".json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
