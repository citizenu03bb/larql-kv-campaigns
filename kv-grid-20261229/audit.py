"""Archive verifier for the grid study (adapted from the control study)."""

import json
import re
import struct
import subprocess
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

import controller

assert __debug__

ROOT = Path("run")
MODEL = Path(open("model.sha256").readline().split()[1]).parent
TOK = Tokenizer.from_file(str(MODEL / "tokenizer.json"))


def enc(s):
    return TOK.encode(s, add_special_tokens=False).ids


def string(xs):
    return TOK.decode(xs, skip_special_tokens=False)


def rows(path, n):
    res = {}
    with path.open("rb") as f:
        for l in range(24):
            width = 1024 if l % 6 == 5 else 512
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


def logits_info(path):
    z = np.fromfile(path, "<f4")
    assert len(z) == 262144 and np.isfinite(z).all()
    ix = int(z.argmax())
    best = float(z[ix])
    tmp = z.copy()
    tmp[ix] = -np.inf
    return ix, float(best - tmp.max()), z


def validate():
    subprocess.run(
        ["sha256sum", "-c", "--quiet", "freeze.sha256", "parents.sha256", "run.sha256"],
        check=True,
    )
    receipt = json.load(open(ROOT / "receipt.json"))
    assert receipt["rc"] == 0 and receipt["elapsed"] <= 1800
    assert json.load(open(ROOT / "post.json"))["files"] == 17
    stats = (ROOT / "stats").read_text().splitlines()
    for k, v in [("MemoryHigh", 22), ("MemoryMax", 24), ("MemorySwapMax", 8)]:
        assert f"{k}={v * 2**30}" in stats
    return receipt["elapsed"]


def walk():
    trace = [
        ln.split()
        for ln in (ROOT / "run.log").read_text().splitlines()
        if re.match(r"^\d+ ", ln)
    ]
    jobs = {}
    total = 0
    for line in (ROOT / "jobs.jsonl").read_text().splitlines():
        j = json.loads(line)
        name = j["name"]
        assert name not in jobs
        jobs[name] = j
        n = j["n"]
        a = rows(ROOT / (name + ".input"), n)
        seq, leads = [], []
        for i in range(j["count"]):
            token = j["ids"][i] if i < len(j["ids"]) else seq[-1]
            if i >= len(j["ids"]):
                assert token not in (1, 106)
            path = ROOT / f"{name}_{i}"
            b = rows(path.with_suffix(".kv"), n + i + 1)
            assert all(b[k] == v for k, v in a.items())
            a = b
            ix, gap, _ = logits_info(path.with_suffix(".f32"))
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
        == len(list(ROOT.glob("*.kv")))
        == len(list(ROOT.glob("*.f32")))
    )
    assert len(jobs) == len(list(ROOT.glob("*.input")))
    return jobs, total


import metric

RIVERS = [["Clyde"], ["Delaware", "Schuylkill"], ["Mersey"], ["Mississippi"], ["Tyne"], ["Ohio"]]
CODES = [["GLA"], ["PHL"], ["LPL"], ["MSP"], ["NCL"], ["CVG"]]
P = metric.labels([[], []], [[], []], [[], []])["P"]


def label(q, r):
    if q == "P":
        return P[r % 2] + (["England"] if r % 2 == 0 else [])
    if q == "H":
        return CODES[r]
    return [s for a in RIVERS[r] for s in (a, a + " River", "River " + a)]


def verify(jobs):
    """Rebuild every input here from the archived caches, without controller.patch."""
    assert json.loads(Path("plan.json").read_text()) == json.loads(json.dumps(controller.plan()))
    base = [rows(controller.NATIVE[r // 2] / f"BP{r % 2}.input", 5) for r in range(6)]
    raw = controller.DIRECTION.read_bytes()
    assert rows(ROOT / "zero.input", 5) == base[0]
    for ext in ("kv", "f32"):
        assert (ROOT / f"zero_0.{ext}").read_bytes() == (controller.NATIVE[0] / f"BP0_0.{ext}").read_bytes()
    assert jobs["zero"]["ids"] == enc(".") and jobs["zero"]["free"] == 0
    expected = ["zero"]
    for m, r in controller.design():
        goal, pos = dict(base[r]), 0
        for l in range(12, 24):
            for k in "KV":
                key = l, k, 4
                size = len(goal[key])
                if m == "I":
                    goal[key] = base[r ^ 1][key]
                else:
                    a = np.frombuffer(goal[key], "<f4")
                    d = np.frombuffer(raw[pos : pos + size], "<f4")
                    goal[key] = (a - d if r % 2 else a + d).tobytes()
                pos += size
        assert pos == len(raw)
        for q, (s, f) in controller.Q.items():
            name = f"{m}_{q}{r}"
            expected.append(name)
            j = jobs[name]
            assert (j["n"], j["ids"], j["free"]) == (5, enc(s), f)
            assert rows(ROOT / (name + ".input"), 5) == goal
    assert list(jobs) == expected


def decide(jobs):
    """Per cell: does the text give the city's own answer, or the swap partner's?"""
    res, lines = {}, ["job\tcity\ttext\town\tpartner\tmin_lead"]
    for m, r in controller.design():
        for q in controller.Q:
            name = f"{m}_{q}{r}"
            j = jobs[name]
            own = metric.score(ROOT, j, label(q, r))
            other = metric.score(ROOT, j, label(q, r ^ 1))
            assert not (own["free"] and other["free"])
            res[name] = dict(city=controller.CITIES[r], text=own["text"], own=own["free"], own_mass=own["mass"],
                             partner=other["free"], partner_mass=other["mass"], leads=j["leads"])
            lines.append(f"{name}\t{controller.CITIES[r]}\t{json.dumps(own['text'])}\t{own['free']}\t{other['free']}\t{min(j['leads']):.4f}")
    Path("answers.tsv").write_text("\n".join(lines) + "\n")
    Path("paths.json").write_text(json.dumps(res, indent=2))
    return {f"{m}{r}": "".join("o" if res[f"{m}_{q}{r}"]["own"] else "p" if res[f"{m}_{q}{r}"]["partner"] else "x" for q in controller.Q)
            for m, r in controller.design()}


if __name__ == "__main__":
    sec = validate()
    jobs, t = walk()
    assert t <= controller.plan()["cap"]
    verify(jobs)
    report = dict(seconds=sec, steps=t, stats=decide(jobs))
    Path("verified.json").write_text(json.dumps(report, indent=2))
    print(report)
