"""Generate the complete model-free intervention schedule before inspecting predictions."""

from pathlib import Path
import json
from collections import Counter
from tokenizers import Tokenizer

assert __debug__
tok = Tokenizer.from_file(
    "/mnt/models/larql-vindexes/gemma-4-e4b-upstream-20260811-q4k.vindex/tokenizer.json"
)


def enc(s):
    return tok.encode(s, add_special_tokens=False).ids


def write(name, data):
    Path(name + ".json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


forms = ["D1", "D2", "Q1", "Q2", "R1", "R2", "S1", "S2"]
bank = {}
for row in json.loads(Path("../kv-continuation-v1/inputs.json").read_text()):
    if row["role"] == "N":
        continue
    f = row["phase"] + row["form"][-1]
    bank[f, row["role"]] = dict(row, form=f, phase="run")
for group, first, subjects, ends, templates in [
    (
        "R",
        "North",
        ["Raleigh", "Bismarck", "Austin"],
        ["Carolina", "Dakota", None],
        ["The U.S. state whose capital is {} is", "In the United States, {} is the capital of"],
    ),
    (
        "S",
        "South",
        ["Johannesburg", "Seoul", "Lima"],
        ["Africa", "Korea", None],
        ["The country containing the city of {} is", "The city of {} is located in"],
    ),
]:
    for k, template in enumerate(templates, 1):
        f = group + str(k)
        left, right = template.split(" {}")
        for role, sub, end in zip("ABC", subjects, ends):
            prompt = template.format(sub)
            x = [2] + enc(left)
            y = enc(" " + sub)
            ids = x + y + enc(right)
            assert ids == [2] + enc(prompt)
            (t,) = enc(" " + first)
            assert ids + [t] == [2] + enc(prompt + " " + first)
            target = []
            if end:
                (b,) = enc(" " + end)
                target = [t, b]
                assert ids + target == [2] + enc(prompt + " " + first + " " + end)
            bank[f, role] = dict(
                phase="run",
                form=f,
                role=role,
                prompt=prompt,
                ids=ids,
                i=len(x),
                j=len(x + y),
                target=target,
                t=t,
            )
plan = []
for f in forms:
    r = bank[f, "A"]
    i, j, t, n = r["i"], r["j"], r["t"], len(r["ids"])
    assert 0 < i < j < n and ((n - j) > 1) == (f[1] == "2")
    roles = "ABCU" if (f, "U") in bank else "ABC"
    for k in roles:
        x = bank[f, k]
        assert (i, j, t, r["ids"][:i], r["ids"][j:]) == (
            x["i"],
            x["j"],
            x["t"],
            x["ids"][:i],
            x["ids"][j:],
        )
        op = "import" if f.startswith("D") and k != "U" else "prefill"
        plan.append(dict(op=op, form=f, name=f + "_" + k, role=k))

    def step(tag, base, s=None, p=None, cut=None, split=None, offset=0):
        plan.append(
            dict(
                op="step",
                name=f + "_" + tag,
                form=f,
                base=f + "_" + base,
                s=f + "_" + s if s else None,
                p=f + "_" + p if p else None,
                cut=cut,
                split=split,
                pos=n + offset,
                token=t if not offset else None,
            )
        )

    for k in roles:
        step(k + k, k)
    step("sham", "A", "A", "A")
    step("full", "A", "B", "B")
    for channel, cut, split in [("X", None, None), ("L", n, 12), ("T", n - 1, None)]:
        if channel == "T" and n - 1 == j:
            continue
        swaps = ["BA", "AB", "CA", "AC", "CB", "BC"]
        if channel == "X" and "U" in roles:
            swaps += ["UA", "AU", "UB", "BU"]
        for pair in swaps:
            base = "B" if "B" in pair and "A" not in pair else "A"
            step(channel + pair, base, *pair, cut, split)
    for k in ["AA", "BB", "XBA", "XAB"]:
        step(k + "_t3", k, offset=1)
        step(k + "_t4", k + "_t3", offset=2)
print(
    Counter(q["op"] for q in plan),
    "prefill positions",
    sum(len(bank[q["form"], q["role"]]["ids"]) for q in plan if q["op"] == "prefill"),
)
assert len(set(q["name"] for q in plan)) == len(plan) == 260
write("inputs", list(bank.values()))
write("plan", plan)
