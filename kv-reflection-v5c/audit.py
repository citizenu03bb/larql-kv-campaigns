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


def ancestry(jobs):
    plan = json.load(open("plan.json"))
    donors = [
        rows(Path(f"../kv-selectivity-v4/run/donor{i}_0.kv"), 5) for i in range(4)
    ]
    common = {k: v for k, v in donors[0].items() if k[2] < 4}
    assert all(all(x[k] == v for k, v in common.items()) for x in donors)
    indices = [(l, "V", 4) for l in range(12, 24)]

    def val(p):
        return np.frombuffer(b"".join(p[k] for k in indices), "<f4").astype(float)

    extra = [rows(Path(f"../kv-centroid-v5b/run/extra{i}_0.kv"), 5) for i in range(12)]
    pool = donors[:2] + extra[:6] + donors[2:] + extra[6:]
    assert all(all(x[k] == v for k, v in common.items()) for x in pool)
    x = np.array([val(p) for p in pool])
    a, b = x[:8].mean(0), x[8:].mean(0)
    _, s, h = np.linalg.svd(np.vstack([x[:8] - a, x[8:] - b]), full_matrices=False)
    assert (s > 1e-8).sum() == 14
    mid, n, e, z = np.fromfile("axis.f64", "<f8").reshape(4, -1)
    assert np.allclose(mid, (a + b) / 2, atol=1e-10, rtol=0) and np.array_equal(
        e, b - a
    )
    assert np.allclose(n, e - h[:14].T @ (h[:14] @ e), atol=1e-10, rtol=0)
    placebo = x[::2].mean(0) - x[1::2].mean(0)
    assert np.allclose(z, placebo / np.linalg.norm(placebo), atol=1e-12, rtol=0)

    def coord(v):
        return (v - mid) @ n / (n @ n)

    assert np.allclose(coord(x), [-0.5] * 8 + [0.5] * 8, atol=1e-10, rtol=0)
    lines = ["method\treceiver\tbefore\tafter\tnorm\tmax_within_error"]
    expected = []

    def verify(key, n, ts, f, inp):
        expected.append(key)
        j = jobs[key]
        assert (j["n"], j["ids"], j["free"]) == (n, ts, f)
        assert rows(root / (key + ".input"), n) == inp, key

    stems = []
    for r, city in enumerate(plan["cities"]):
        verify(f"city{r}", 4, ids(" " + city), 0, common)
        stems.append(rows(root / f"city{r}_0.kv", 5))
    for m in "BMCEWZ":
        for r in range(2):
            cache = stems[r].copy()
            native = val(cache)
            t = coord(native)
            v = {
                "M": -2 * t * n,
                "C": (-np.sign(t) * 0.5 - t) * n,
                "E": -np.sign(t) * e,
                "W": 2 * t * n,
                "Z": -np.sign(t) * np.linalg.norm(-2 * t * n) * z,
                "B": n * 0,
            }[m]
            if m != "B":
                y = native.astype("<f4") + v.astype("<f4")
                pos = 0
                for key in indices:
                    size = len(cache[key]) // 4
                    cache[key] = y[pos : pos + size].tobytes()
                    pos += size
                assert pos == 7168
            after = coord(val(cache))
            within = np.abs(h[:14] @ (val(cache) - native)).max()
            if m in "MC":
                assert (
                    abs(after - (-t if m == "M" else -0.5 * np.sign(t))) < 1e-6
                    and within < 1e-5
                )
            lines.append(f"{m}\t{r}\t{t}\t{after}\t{np.linalg.norm(v)}\t{within}")
            for q in "PT" if m in "WZ" else "PTRHN":
                s, f = plan["qs"][q]
                verify(m + q + str(r), 5, ids(s), f, cache)
            if m == "B" and r == 0:
                verify("zero", 5, ids("."), 0, stems[0])
    assert list(jobs) == expected
    Path("coordinates.tsv").write_text("\n".join(lines) + "\n")
    for ext in ("kv", "f32"):
        assert (root / ("zero_0." + ext)).read_bytes() == (
            root / ("BP0_0." + ext)
        ).read_bytes()


uk = r"(?:the )?(?:United Kingdom|UK|U\.K|Great Britain)"
us = r"(?:the )?(?:United States|USA|US|U\.S\.A|U\.S)"
labels = dict(
    P=[uk + "|England", us],
    T=[uk, us],
    R=[r"(?:the )?(?:River )?Tyne", r"(?:the )?(?:River )?Ohio"],
    H=["NCL", "CVG"],
    N=["N", "C"],
)


def identify(q, j):
    raw = string(j["seq"])
    for who, label in enumerate(labels[q]):
        match = re.match(
            r"""^[\s"'‘’“”*\x60]*(?:""" + label + r")(?!\w)",
            raw,
            re.I if q in "PTR" else 0,
        )
        if match:
            n = next(
                i
                for i in range(1, len(j["seq"]) + 1)
                if len(string(j["seq"][:i])) >= match.end()
            )
            return who, min(j["leads"][:n])
    return None, None


def verdict(jobs):
    table = ["job\toutput\towner\tmin_margin\tall_margins"]
    scores = {}
    for k, j in jobs.items():
        if len(k) != 3:
            continue
        who, gap = identify(k[1], j)
        scores[k] = (who, gap is not None and gap >= 0.25)
        table.append(
            "\t".join(
                map(
                    str,
                    [
                        k,
                        json.dumps(string(j["seq"]), ensure_ascii=False),
                        who,
                        gap,
                        ",".join(f"{x:.4f}" for x in j["leads"]),
                    ],
                )
            )
        )
    Path("answers.tsv").write_text("\n".join(table) + "\n")
    ref = {
        q: all(scores["B" + q + str(r)] == (r, True) for r in [0, 1]) for q in "PTRHN"
    }
    veto = [k for k, (w, _) in scores.items() if k[0] in "WZ" and w == 1 - int(k[2])]
    report = {}
    for m in "MCE":
        local = []
        for r in (0, 1):
            good = [
                q
                for q in "PTRHN"
                if ref[q] and scores.get(m + q + str(r)) == (r ^ int(q in "PT"), True)
            ]
            local.append("".join(good))
        report[m] = dict(
            valid=local, strict_before_tail_review=not veto and local == ["PTRHN"] * 2
        )
    return dict(ref=ref, control_veto=veto, results=report)


if __name__ == "__main__":
    elapsed = validate()
    jobs, total = walk()
    ancestry(jobs)
    assert total <= 439
    obj = dict(steps=total, jobs=len(jobs), seconds=elapsed, **verdict(jobs))
    Path("verified.json").write_text(json.dumps(obj, indent=2) + "\n")
    print(obj)
