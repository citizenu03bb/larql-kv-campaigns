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
    buf = Path("../kv-selectivity-v4/direction.f32").read_bytes()
    vals = Path("D-values.f32").read_bytes()
    blocks = {}
    pos = 0
    for l in range(12, 24):
        for k in "KV":
            key = (l, k, 4)
            width = len(donors[0][key])
            segment = buf[pos : pos + width]
            pos += width
            a, b, c, d = [np.frombuffer(x[key], "<f4") for x in donors]
            assert (((c + d) - (a + b)) / 2).tobytes() == segment
            blocks[key] = np.frombuffer(segment, "<f4")
    assert pos == len(buf) and vals == b"".join(
        x.tobytes() for k, x in blocks.items() if k[1] == "V"
    )
    expected = []

    def verify(key, n, ts, f, inp):
        expected.append(key)
        j = jobs[key]
        assert (j["n"], j["ids"], j["free"]) == (n, ts, f)
        assert rows(root / (key + ".input"), n) == inp, key

    stems = []
    for r, name in enumerate(plan["cities"]):
        verify(f"city{r}", 4, ids(" " + name), 0, common)
        stems.append(rows(root / f"city{r}_0.kv", 5))
    assert {k: v for k, v in stems[0].items() if k[2] != 4} == common
    for m in "BVDKWZF":
        for r in (0, 1):
            cache = stems[r].copy()
            for key, direction in blocks.items():
                if (
                    key[1]
                    not in dict(B="", V="V", D="KV", K="K", W="V", Z="V", F="V")[m]
                ):
                    continue
                a = np.frombuffer(stems[r][key], "<f4")
                if m == "Z":
                    u, v, w, x = [np.frombuffer(p[key], "<f4") for p in donors]
                    alt = ((u + w) - (v + x)) * 0.5
                    direction = alt * np.float32(
                        np.linalg.norm(direction.astype(float))
                        / np.linalg.norm(alt.astype(float))
                    )
                result = a + direction * ((-1 if r else 1) * (-1 if m == "W" else 1))
                if m == "F":
                    for part, src in zip(np.split(result, 2), np.split(a, 2)):
                        part *= np.float32(
                            np.linalg.norm(src.astype(float))
                            / np.linalg.norm(part.astype(float))
                        )
                        assert np.isclose(
                            np.linalg.norm(part), np.linalg.norm(src), rtol=1e-6
                        )
                cache[key] = result.tobytes()
                assert cache[key] != stems[r][key]
            for q in "PT" if m in "KWZ" else "PTRHN":
                s, f = plan["qs"][q]
                verify(m + q + str(r), 5, ids(s), f, cache)
            if m == "B" and r == 0:
                verify("zero", 5, ids("."), 0, stems[0])
    assert list(jobs) == expected
    for ext in ("kv", "f32"):
        assert (root / ("zero_0." + ext)).read_bytes() == (
            root / ("BP0_0." + ext)
        ).read_bytes()


uk = r"(?:the )?(?:United Kingdom|UK|U\.K|Great Britain)"
us = r"(?:the )?(?:United States|USA|US|U\.S\.A|U\.S)"
labels = dict(
    P=[uk + "|Scotland", us],
    T=[uk, us],
    R=[r"(?:the )?(?:River )?Clyde", r"(?:the )?(?:River )?(?:Delaware|Schuylkill)"],
    H=["GLA", "PHL"],
    N=["G", "P"],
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
    for m in "VDKF":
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
    assert total <= 469
    obj = dict(steps=total, jobs=len(jobs), seconds=elapsed, **verdict(jobs))
    Path("verified.json").write_text(json.dumps(obj, indent=2) + "\n")
    print(obj)
