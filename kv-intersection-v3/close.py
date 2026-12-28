"""Read-only with respect to the worker. Validate end-to-end before publishing local tables."""

import csv
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from audit import audit
from decision import decide

if not __debug__:
    raise SystemExit(2)


def load(p):
    return json.loads(Path(p).read_text())


def save(p, obj):
    file = Path(p)
    if file.exists():
        assert load(p) == obj
    else:
        file.write_text(
            json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )


def verify_manifest(*manifests):
    subprocess.run(["sha256sum", "-c", "--quiet", *manifests], check=True)


def register(file, files):
    if not Path(file).exists():
        with open(file, "x") as out:
            for path in sorted(files):
                assert path.is_file() and not path.is_symlink()
                print(
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                    str(path),
                    sep="  ",
                    file=out,
                )
    verify_manifest(file)


assert (
    hashlib.sha256(Path("freeze.sha256").read_bytes()).hexdigest()
    == "aa35e6b0f4f270f3f15d53b17e1b29d1a12eb4882d91c226c5d1854e09056093"
)
verify_manifest("freeze.sha256", "parents.sha256")
old = Path("../kv-continuation-v2")
subprocess.run(
    ["sha256sum", "--quiet", "-c", "run.sha256", "results.sha256", "freeze.sha256"],
    cwd=old,
    check=True,
)
start, rec, post, done = (
    load("run/" + k)
    for k in ("permission", "receipt.json", "post.json", "completed.json")
)
assert rec["rc"] == 0 and 0 < rec["elapsed"] <= 2700 and post["files"] == 17
assert (
    Path("freeze.sha256").stat().st_mtime
    < start["pre"]["time"]
    <= start["model_before"]
    < start["ready"]["time"]
    < rec["after"]["time"]
    < post["model_after"]
)
assert not start["ready"]["heavy"] and not any(
    x[1] in ("kv", "kv_continuation") for x in rec["after"]["heavy"]
)
stats = Path("run/stats").read_text().splitlines()


def values(k):
    return [
        int(s.split("=")[1])
        for s in stats
        if s.startswith(k + "=") and s.split("=")[1].isdigit()
    ]


for key, cap in [("MemoryHigh", 22), ("MemoryMax", 24), ("MemorySwapMax", 8)]:
    assert set(values(key)) == {cap * 2**30}
peaks = [max(values(k)) for k in ("MemoryPeak", "MemorySwapPeak")]
assert peaks[0] <= 24 * 2**30 and peaks[1] <= 8 * 2**30
register("run.sha256", Path("run").iterdir())
v = audit()
assert v["imports"] == 26 and v["prefills"] == 6 and v["positions"] == 60 + v["decodes"]
assert v["decodes"] + len(v["skipped"]) == 112 and len(v["factors"]) == 80
assert done["counts"] == {"prefill": 6, "step": v["decodes"], "import": 26}
refs = {g + num + "_" + role * 2 for g in "DQRS" for num in "12" for role in "AB"}
assert refs == set(v["references"]) and refs.isdisjoint(done["tops"])
assert sum(k.endswith(("_sham", "_full")) for k in done["tops"]) == 10
assert sorted(done["skipped"]) == v["skipped"] and done["tops"] == {
    k: s["top"] for k, s in v["scores"].items() if k not in refs
}
save("verified.json", v)
d = decide(v)
t = Tokenizer.from_file(
    "/mnt/models/larql-vindexes/gemma-4-e4b-upstream-20260811-q4k.vindex/tokenizer.json"
)
bank = {r["form"] + "_" + r["role"]: r for r in load("inputs.json")}
# Independent categorical decisions from raw vectors, including ties.
z = {
    k: np.fromfile(
        (old if k in refs else Path(".")) / "run" / (k + ".f32"), dtype="<f4"
    ).astype(float)
    for k in v["scores"]
}
previous = load(old / "verified.json")["scores"]
assert all(v["scores"][k] == previous[k] for k in refs)


def gap(vec, token):
    return vec[token] - np.max(np.delete(vec, token))


def piece(x):
    return t.id_to_token(int(x))


def txt(ids):
    return json.dumps(t.decode(ids, skip_special_tokens=False), ensure_ascii=False)


tables = {"baseline": [], "matrix": [], "tails": [], "summary": []}
for f, r in d["forms"].items():
    x, y = [bank[f + "_" + k]["target"][1] for k in "AB"]
    t1 = bank[f + "_A"]["t"]

    def zz(arm, f=f):
        return z[f + "_" + arm]

    def margin(arm, x=x, y=y, zz=zz):
        return zz(arm)[y] - zz(arm)[x]

    def gen(arm, zz=zz):
        return int(zz(arm).argmax())

    lo, hi = margin("AA"), margin("BB")
    ok = gap(zz("AA"), x) >= 0.25 and gap(zz("BB"), y) >= 0.25 and hi - lo >= 2
    fresh = f[0] in "GH"
    ok = ok and (not fresh or min(gap(zz(k), t1) for k in "AB") >= 0.10)
    for role in "ABC" if fresh else "AB":
        used = gen(role) if fresh else t1
        parent = bank[f + "_" + role]
        tables["baseline"].append(
            [
                f,
                role,
                parent["prompt"],
                piece(gen(role)),
                piece(t1),
                "greedy" if fresh else "provided",
                piece(used),
                gap(zz(role), t1),
                piece(gen(role * 2)),
                txt([used, gen(role * 2)]),
            ]
        )
    for family in ("I", "X"):
        if family not in r:
            continue
        res = r[family]
        assert ok == res["eligible"]
        ba, ab = family + "BA", family + "AB"
        raw = None
        if ok:
            for label, one, two in [("first", y, x), ("second", x, y)]:
                if min(gap(zz(ba), one), gap(zz(ab), two)) >= 0.25:
                    raw = label
        wrong = []
        for pair in ("BA", "AB", "CA", "AC", "CB", "BC", "UA", "AU", "UB", "BU"):
            arm = family + pair
            if f + "_" + arm not in z:
                continue
            forbidden = None
            if "C" in pair or "U" in pair:
                forbidden = x if "B" in pair else y
                if gap(zz(arm), forbidden) >= 0:
                    wrong.append(pair)
            winner = gen(arm)
            receiver = pair[1] if pair[1] in "AB" else pair[0]
            used = gen(receiver) if fresh else t1
            tables["matrix"].append(
                [
                    f,
                    family,
                    pair,
                    receiver,
                    piece(used),
                    piece(winner),
                    txt([used, winner]),
                    gap(zz(arm), winner),
                    zz(arm)[x],
                    zz(arm)[y],
                    margin(arm),
                    piece(forbidden) if forbidden else "",
                    pair in wrong,
                ]
            )
        assert raw == res["raw"] and set(res["violations"]) == set(wrong)
        specific = raw if not wrong else None
        assert specific == res["specific"]
        strict = None
        if specific:
            expected = [hi, lo] if raw == "first" else [lo, hi]
            errors = [margin(ba) - expected[0], margin(ab) - expected[1]]
            if (
                max(abs(errors[0]), abs(errors[1]), abs(sum(errors)))
                <= (hi - lo) * 0.25
            ):
                strict = raw
        assert strict == res["strict"]
        vals = [lo, hi, margin(ba), margin(ab)]
        assert vals == [res[k] for k in ("mAA", "mBB", "mBA", "mAB")]
        if hi != lo:
            xfer = [(val - lo) / (hi - lo) for val in vals[2:]]
            assert np.allclose(
                [*xfer, 1 - sum(xfer)],
                [res[k] for k in ("u", "v", "w")],
                rtol=0,
                atol=1e-12,
            )
        tables["summary"].append(
            [
                f,
                family,
                piece(gen("AA")),
                piece(gen("BB")),
                piece(gen(ba)),
                piece(gen(ab)),
                hi - lo,
                res["u"],
                res["v"],
                res["w"],
                ok,
                raw,
                ",".join(wrong),
                specific,
                strict,
            ]
        )
    if not fresh:
        continue
    for arm in ("AA", "BB", "IBA", "IAB"):
        ids = [gen(arm[-1]), gen(arm)] + [
            gen(arm + tag) for tag in ("_t3", "_t4") if f + "_" + arm + tag in z
        ]
        tables["tails"].append(
            [f, arm, " ".join(map(str, ids)), txt(ids), len(set(ids)) < len(ids)]
        )
for criterion, successes in d["transfer"].items():
    assert successes == [
        f for f in ("G1", "H1") if d["forms"][f]["I"][criterion] == "first"
    ]
assert (
    len(tables["matrix"]) == 80
    and len(tables["summary"]) == 12
    and len(tables["tails"]) == 8
)
save("decision.json", d)
for key, head in {
    "baseline": "form role prompt top_t1 expected_t1 method used_t1 gap_expected_t1 top_t2 response",
    "matrix": "form family arm receiver used_t1 top response lead logit_a logit_b b_minus_a forbidden violation",
    "tails": "form arm ids decoded repeated_id",
    "summary": "form family AA BB BA AB D0 u v w eligible raw violations specific strict",
}.items():
    out = Path(key + ".tsv")
    if out.exists():
        with out.open(newline="") as stream:
            assert list(csv.reader(stream, delimiter="\t")) == [head.split()] + [
                ["" if item is None else str(item) for item in row]
                for row in tables[key]
            ]
        continue
    with out.open("x") as stream:
        tab = csv.writer(stream, delimiter="\t", lineterminator="\n")
        tab.writerow(head.split())
        tab.writerows(tables[key])
print("Verification OK", v["calls"], v["positions"], rec["elapsed"], peaks)
