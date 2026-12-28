"""Frozen decisions, independent of file order, on verified scores only."""

from pathlib import Path
import json


def classify(ma, mb, ba, ab, fw, reverse, ok, violations):
    d = mb - ma
    eligible = ok and d >= 2.0
    u, v, w = (
        ((ba - ma) / d, (ab - ma) / d, (mb - ba - ab + ma) / d) if d != 0 else (None, None, None)
    )
    raw = ("first" if fw else "second" if reverse else None) if eligible else None
    specific = raw if not violations else None
    strict = None
    if specific and abs(w) <= 0.25:
        x = int(raw == "first")
        if abs(u - x) <= 0.25 and abs(v - (1 - x)) <= 0.25:
            strict = raw
    return dict(
        eligible=eligible,
        raw=raw,
        specific=specific,
        strict=strict,
        violations=violations,
        mAA=ma,
        mBB=mb,
        mBA=ba,
        mAB=ab,
        D0=d,
        u=u,
        v=v,
        w=w,
    )


def decide(audit):
    data = audit["scores"]
    out = {}
    groups = {}
    for f in ("D1", "D2", "Q1", "Q2", "R1", "R2", "S1", "S2"):

        def g(name, key):
            return data[f + "_" + name]["targets"][key]["gap"]

        def m(name):
            r = data[f + "_" + name]["targets"]
            return r["B"]["logit"] - r["A"]["logit"]

        def wins(name, key):
            return g(name, key) >= 0.25

        row = dict(t1=[g(k, "t1") for k in "AB"], conditional=[g(k + k, k) for k in "AB"])
        for family in ("X", "L", "T"):
            if family == "T" and f[1] == "1":
                continue
            ba, ab = family + "BA", family + "AB"
            controls = ["CA", "AC", "CB", "BC"]
            if f in ("D1", "Q1") and family == "X":
                controls += ["UA", "AU", "UB", "BU"]
            bad = [k for k in controls if g(family + k, "B" if "A" in k else "A") >= 0]
            row[family] = classify(
                m("AA"),
                m("BB"),
                m(ba),
                m(ab),
                wins(ba, "B") and wins(ab, "A"),
                wins(ba, "A") and wins(ab, "B"),
                min(row["conditional"]) >= 0.25,
                bad,
            )
        out[f] = row
    for family in ("X", "L", "T"):
        groups[family] = {}
        for level in ("raw", "specific", "strict"):
            pair = {}
            for group in "DQRS":
                votes = {r[family][level] for f, r in out.items() if f[0] == group and family in r}
                pair[group] = next(iter(votes)) if len(votes) == 1 else None
            direction = pair["D"]
            successes = sum(pair[k] == direction for k in "QRS") if direction else None
            groups[family][level] = dict(
                pair=pair, replicated=successes, transversal=successes == 3
            )
    return dict(forms=out, groups=groups)


if __name__ == "__main__":
    data = json.loads(Path("verified.json").read_text())
    print(json.dumps(decide(data), ensure_ascii=False, indent=2, allow_nan=False))
