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


def validate():
    subprocess.run(
        [
            "sha256sum",
            "-c",
            "--quiet",
            "freeze.sha256",
            "worker.sha256",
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


def score(j, q, r):
    seq = j["seq"]
    g = j["leads"]
    if q in "PTU":
        return seq[0] == ids([" Au", " Ag", " Cu"][r])[0] and g[0] >= 0.25
    if q == "N":
        t = ids([" 79", " 47"][r])
        return (
            seq[:3] == t
            and len(seq) >= 4
            and not string(seq[3:]).startswith(tuple("0123456789"))
            and min(g[:3]) >= 0.25
        )
    assert q == "M"
    text = string(seq)
    match = re.match(r" (\d{3})(?:\.(\d+)|(?=[^\d.]))", text)
    if not match:
        return False
    number = float(match[0])
    return abs(number - [196.97, 107.87][r]) <= 0.5 and min(g[:4]) >= 0.25


def ancestry(jobs):
    plan = json.load(open("plan.json"))
    names = plan["names"]
    symbols = plan["symbols"]
    expected = []

    def submit(key, state, s, free=0):
        n, a = state
        tokens = ids(s)
        j = jobs[key]
        expected.append(key)
        assert (j["n"], j["ids"], j["free"]) == (n, tokens, free)
        assert rows(root / (key + ".input"), n) == a, key
        if not free:
            return (
                n + len(tokens),
                rows(root / f"{key}_{len(tokens) - 1}.kv", n + len(tokens)),
            )

    def splice(a, b, mode):
        n, parent = a
        m, src = b
        assert n == m and all(src[k] == v for k, v in parent.items() if k[2] < n - 1)
        d = {
            k: (src[k] if k[0] >= 12 and k[2] == n - 1 and mode in (k[1], "I") else v)
            for k, v in parent.items()
        }
        assert d != parent and d != src
        return n, d

    def probe(m, q, r, a):
        submit(m + q + str(r), a, *plan["qs"]["P" if q == "U" else q])

    def panel(m, states):
        for r in range(2):
            probe(m, "P", r, states[r])
        if m in "BJCX" or all(score(jobs[f"{m}P{r}"], "P", 1 - r) for r in range(2)):
            for q in "TNM":
                for r in range(2):
                    probe(m, q, r, states[r])

    start = (1, {k: v for k, v in rows(old / "G1_A.kv", 8).items() if k[2] == 0})
    a = submit("bare", start, plan["stem"])
    bodies = [submit("subject" + str(r), a, names[r]) for r in range(2)]
    panel("B", bodies)
    panel("J", [splice(bodies[r], bodies[1 - r], "I") for r in range(2)])
    h = submit("front", start, plan["prefix"])
    slots = {}
    for r in range(2):
        f = submit("header" + str(r), h, names[r] + " is")
        for i in range(2):
            slots[r, i] = submit(f"slot{r}{i}", f, symbols[i])
    for m in "CXIV":
        states = []
        for r in range(2):
            c, x = slots[r, r], slots[r, 1 - r]
            source = {"C": c, "X": x}.get(m) or splice(c, x, m)
            a = submit("rest" + m + str(r), source, ". The chemical element")
            if m == "C" and r == 0:
                submit("self", c, ".")
                for ext in ("kv", "f32"):
                    assert (root / ("self_0." + ext)).read_bytes() == (
                        root / ("restC0_0." + ext)
                    ).read_bytes()
            states.append(submit("owner" + m + str(r), a, names[r]))
            u = submit("other" + m + str(r), a, names[2])
            probe(m, "U", r, u)
        panel(m, states)
    assert list(jobs) == expected


def verdict(jobs):
    table = ["job\toutput\town\topposite\tCu\tleads"]
    for k, j in jobs.items():
        if not j["free"]:
            continue
        q = k[1]
        r = int(k[2])
        flags = [score(j, q, i) for i in (r, 1 - r)] + [
            score(j, q, 2) if q == "U" else "-"
        ]
        table.append(
            "\t".join(
                map(
                    str,
                    [
                        k,
                        json.dumps(string(j["seq"]), ensure_ascii=False),
                        *flags,
                        ",".join(f"{x:.4f}" for x in j["leads"]),
                    ],
                )
            )
        )
    Path("answers.tsv").write_text("\n".join(table) + "\n")

    def both(m, q, mode):
        return all(
            f"{m}{q}{r}" in jobs
            and score(jobs[f"{m}{q}{r}"], q, 2 if q == "U" else r ^ mode)
            for r in range(2)
        )

    result = {}
    for m in "BJCXIV":
        ref = "B" if m in "BJ" else "C"
        qs = "PTNM" + ("U" if ref == "C" else "")
        admissible = [q for q in qs if both(ref, q, 0)]
        moved = [q for q in qs if q != "U" and both(m, q, 1)]
        preserved = [q for q in qs if both(m, q, 0)]
        result[m] = dict(
            reference_ok=admissible,
            moved=moved,
            kept=preserved,
            selective_before_tail_review=admissible == list(qs)
            and moved == list("PT")
            and preserved == list(qs[2:]),
        )
    return result


if __name__ == "__main__":
    elapsed = validate()
    jobs, total = walk()
    ancestry(jobs)
    assert total <= 491
    obj = dict(steps=total, jobs=len(jobs), seconds=elapsed, methods=verdict(jobs))
    Path("verified.json").write_text(json.dumps(obj, indent=2) + "\n")
    print(obj)
