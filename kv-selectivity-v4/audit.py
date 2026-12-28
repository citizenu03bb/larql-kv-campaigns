"""Offline-only. Rebuild ancestry by row bytes, replay the trace and recover each decision."""

import json, re, struct, subprocess
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

assert __debug__
root = Path("run")
old = Path("../kv-intersection-v3/run")
tok = Tokenizer.from_file(
    str(Path(open("model.sha256").readline().split()[1]).parent / "tokenizer.json")
)


def ids(s):
    return tok.encode(s, add_special_tokens=False).ids


def string(x):
    return tok.decode(x, skip_special_tokens=False)


def rows(path, n):
    res = {}
    with path.open("rb") as f:
        for l in range(24):
            width = (512, 1024)[l % 6 == 5]
            for k in "KV":
                assert f.read(8) == struct.pack("<II", l, width)
                for i in range(n):
                    b = f.read(4 * width)
                    assert (
                        len(b) == 4 * width
                        and np.isfinite(np.frombuffer(b, "<f4")).all()
                    )
                    res[l, k, i] = b
        assert not f.read()
    return res


def logits(path):
    z = np.fromfile(path, "<f4")
    assert len(z) == 262144 and np.isfinite(z).all()
    ix = int(z.argmax())
    best = z[ix]
    z[ix] = -np.inf
    return ix, float(best - z.max())


def walk():
    trace = [
        ln.split()
        for ln in (root / "run.log").read_text().splitlines()
        if re.match(r"^\d+ ", ln)
    ]
    jobs = {}
    total = 0
    for line in (root / "jobs.jsonl").read_text().splitlines():
        j = json.loads(line)
        name = j["name"]
        assert name not in jobs
        jobs[name] = j
        n = j["n"]
        a = rows(root / (name + ".input"), n)
        seq = []
        leads = []
        for i in range(j["count"]):
            token = j["ids"][i] if i < len(j["ids"]) else seq[-1]
            if i >= len(j["ids"]):
                assert token not in (1, 106)
            path = root / f"{name}_{i}"
            b = rows(path.with_suffix(".kv"), n + i + 1)
            assert all(b[k] == v for k, v in a.items())
            a = b
            ix, gap = logits(path.with_suffix(".f32"))
            assert trace[total] == [str(total + 1), name, str(token), str(ix)]
            total += 1
            if i >= len(j["ids"]) - 1:
                seq.append(ix)
                leads.append(gap)
        assert seq == j["seq"] and leads == j["leads"] and len(seq) >= 1
        assert len(seq) <= 1 + j["free"] and (
            len(seq) == 1 + j["free"] or seq[-1] in (1, 106)
        )
    assert (
        total
        == len(trace)
        == len(list(root.glob("*.kv")))
        == len(list(root.glob("*.f32")))
    )
    assert len(jobs) == len(list(root.glob("*.input")))
    return jobs, total


def prompt_ok(j, r):
    return (
        j["seq"][:2] == ids((" United Kingdom", " United States")[r])
        and j["leads"][0] >= 0.1
        and j["leads"][1] >= 0.25
    )


def ancestry(jobs):
    spec = json.load(open("plan.json"))
    qmap = spec["questions"]
    p = [rows(old / f"G1_{s}.kv", 8) for s in "AB"]
    expected = []

    def check(name, n, tokens, free, parent):
        expected.append(name)
        j = jobs[name]
        assert (j["n"], j["ids"], j["free"]) == (n, tokens, free)
        assert rows(root / (name + ".input"), n) == {
            k: v for k, v in parent.items() if k[-1] < n
        }, name

    def change(m, r, a):
        b = a.copy()
        for (l, k, i), v in a.items():
            if i != 4 or l < 12:
                continue
            if m in ("I", k):
                b[l, k, i] = p[1 - r][l, k, i]
            if m in "DW":
                x, y, z, t = [np.frombuffer(d[l, k, i], "<f4") for d in donors]
                delta = ((z + t) - (x + y)) / 2
                sign = 1 if (m == "D") == (r == 0) else -1
                b[l, k, i] = (np.frombuffer(v, "<f4") + sign * delta).tobytes()
        return b

    def ask(m, q, r):
        s, f = qmap[q]
        check(m + q + str(r), 5, ids(s), f, change(m, r, p[r]))

    for q in "PTRHN":
        for r in range(2):
            ask("B", q, r)
    check("self", 5, ids(" is"), 0, p[0])
    for ext in ("kv", "f32"):
        assert (root / ("self_0." + ext)).read_bytes() == (
            root / ("BP0_0." + ext)
        ).read_bytes()
    for r in range(2):
        s = "AB"[r]
        t, g = logits(old / f"G1_{s}.f32")
        assert g >= 0.1 and [t] == ids(" United")
        assert all(v == p[1 - r][k] for k, v in p[r].items() if k[2] < 4)
        check("lateB" + str(r), 8, [t], 2, p[r])
        check("lateL" + str(r), 8, [t], 2, change("I", r, p[r]))
        for q in "RHN":
            suffix, f = qmap[q]
            toks = ids(suffix)
            n = len(toks) + 4
            a = rows(root / f"B{q}{r}_{len(toks) - 2}.kv", n)
            check("L" + q + str(r), n, toks[-1:], f, change("I", r, a))
    for m in "IKVD":
        if m == "D":
            donors = []
            for i, city in enumerate(spec["cities"]):
                check(f"donor{i}", 4, ids(city), 0, p[0])
                donors.append(rows(root / f"donor{i}_0.kv", 5))
            for r in range(2):
                ask("W", "P", r)
        for r in range(2):
            ask(m, "P", r)
        if m == "I" or all(
            prompt_ok(jobs[f"BP{r}"], r) and prompt_ok(jobs[f"{m}P{r}"], 1 - r)
            for r in range(2)
        ):
            for q in "TRHN":
                for r in range(2):
                    ask(m, q, r)
    assert list(jobs) == expected


answers = {
    "P": (("United Kingdom",), ("United States",)),
    "R": (("Thames", "River Thames"), ("Chicago River",)),
    "H": (("Heathrow", "London Heathrow"), ("O'Hare", "Chicago O'Hare")),
    "N": (("L",), ("C",)),
}
answers["T"] = answers["P"]


def classify(q, j):
    raw = string(j["seq"]).lstrip().replace("’", "'")
    for r, opts in enumerate(answers[q]):
        for opt in opts:
            if not re.match(re.escape(opt) + r"\b", raw):
                continue
            n = next(
                i
                for i in range(1, len(j["seq"]) + 1)
                if string(j["seq"][:i]).lstrip().replace("’", "'").startswith(opt)
            )
            ok = prompt_ok(j, r) if q in "PT" else min(j["leads"][:n]) >= 0.25
            return r, ok
    return None, False


def summary(jobs):
    table = ["job\toutput\towner\tpass_margin\tleads"]
    scores = {}
    for name, j in jobs.items():
        if name.startswith("donor") or name == "self":
            continue
        if name.startswith("late"):
            j = dict(
                seq=ids(" United") + j["seq"],
                leads=[logits(old / ("G1_" + "AB"[int(name[-1])] + ".f32"))[1]]
                + j["leads"],
            )
            q = "P"
        else:
            q = name[1]
        r, ok = classify(q, j)
        scores[name] = (r, ok)
        table.append(
            "\t".join(
                [
                    name,
                    json.dumps(string(j["seq"]), ensure_ascii=False),
                    str(r),
                    str(ok),
                    ",".join("%.4f" % x for x in j["leads"]),
                ]
            )
        )

    def pair(m, q, flip):
        return all(scores.get(f"{m}{q}{r}") == (r ^ flip, True) for r in range(2))

    refs = {q: pair("B", q, 0) for q in "PTRHN"}
    veto = any(scores["WP" + str(r)][0] == 1 - r for r in range(2))
    decision = {}
    for m in "IKVD":
        switched = [q for q in refs if refs[q] and pair(m, q, 1)]
        kept = [q for q in refs if refs[q] and pair(m, q, 0)]
        decision[m] = dict(
            switched=switched,
            kept=kept,
            full="T" in [name[1] for name in scores if name.startswith(m)],
            strict_before_tail_review=switched == list("PT")
            and kept == list("RHN")
            and not (m == "D" and veto),
            donor_profile=len(switched) == 5,
        )
    Path("answers.tsv").write_text("\n".join(table) + "\n")
    return dict(admissible=refs, W_veto=veto, methods=decision)


def validate():
    subprocess.run(
        [
            "sha256sum",
            "-c",
            "--quiet",
            "freeze.sha256",
            "engine.sha256",
            "libs.sha256",
            "parents.sha256",
            "run.sha256",
        ],
        check=True,
    )
    receipt = json.load(open(root / "receipt.json"))
    assert receipt["rc"] == 0 and receipt["elapsed"] <= 1800
    assert json.load(open(root / "post.json"))["files"] == 17
    stats = (root / "stats").read_text().splitlines()
    for k, v in [("MemoryHigh", 22), ("MemoryMax", 24), ("MemorySwapMax", 8)]:
        assert f"{k}={v * 2**30}" in stats
    return receipt["elapsed"]


if __name__ == "__main__":
    elapsed = validate()
    jobs, total = walk()
    ancestry(jobs)
    assert total <= 521
    obj = dict(steps=total, jobs=len(jobs), seconds=elapsed, **summary(jobs))
    Path("verified.json").write_text(json.dumps(obj, indent=2) + "\n")
    print(obj)
