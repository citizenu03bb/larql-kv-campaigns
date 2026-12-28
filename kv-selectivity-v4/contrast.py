"""Descriptive only. Compare the first decision where the two natural paths disagree."""

from pathlib import Path
import numpy as np
import json
from audit import string

run = Path("run")
jobs = {
    j["name"]: j for j in map(json.loads, (run / "jobs.jsonl").read_text().splitlines())
}


def path(key):
    j = jobs[key]
    return j["seq"], len(j["ids"]) - 1


def z(k, n):
    return np.fromfile(run / f"{k}_{path(k)[1] + n}.f32", "<f4").astype(float)


lines = [
    "method\tprobe\treceiver\tshared\tid0\tid1\tref_gap\tdonor_gap\tobserved_gap\tdonor_fraction\tjs_receiver\tjs_donor"
]


def js(x, y):
    a = x - np.logaddexp.reduce(x)
    b = y - np.logaddexp.reduce(y)
    m = np.logaddexp(a, b) - np.log(2)
    return 0.5 * (np.exp(a) @ (a - m) + np.exp(b) @ (b - m))


for q in "PTRHN":
    roots = ["B" + q + str(i) for i in range(2)]
    a, b = [path(k)[0] for k in roots]
    n = next(i for i, (l, r) in enumerate(zip(a, b)) if l != r)
    for m in "LIKVDW":
        for r in range(2):
            key = m + q + str(r)
            base = roots
            offset = n
            if m == "L" and q == "P":
                key = "lateL" + str(r)
                base = ["lateB0", "lateB1"]
                offset = n - 1
            if key not in jobs:
                continue
            if path(key)[0][:offset] != path(base[r])[0][:offset]:
                continue
            x, y, t = [z(k, offset) for k in [base[r], base[1 - r], key]]
            assert x.argmax() != y.argmax()
            gaps = [v[y.argmax()] - v[x.argmax()] for v in (x, y, t)]
            frac = (gaps[2] - gaps[0]) / (gaps[1] - gaps[0])
            lines.append(
                "\t".join(
                    map(
                        str,
                        [
                            m,
                            q,
                            r,
                            json.dumps(string(a[:n])),
                            a[n],
                            b[n],
                            *[round(v, 5) for v in [*gaps, frac, js(x, t), js(y, t)]],
                        ],
                    )
                )
            )
Path("contrast.tsv").write_text("\n".join(lines) + "\n")
replay = ["branch\tstep\told_top\tnew_top\tmax_abs\trel_l2"]
for name, archive in zip(
    ["lateB0", "lateB1", "lateL0", "lateL1"], ["AA", "BB", "IBA", "IAB"]
):
    for step, suffix in enumerate(["", "_t3", "_t4"]):
        old = np.fromfile(
            f"../kv-intersection-v3/run/G1_{archive}{suffix}.f32", "<f4"
        ).astype(float)
        now = z(name, step)
        assert np.isfinite(old).all() and old.shape == now.shape
        replay.append(
            "\t".join(
                map(
                    str,
                    [
                        name,
                        step + 2,
                        old.argmax(),
                        now.argmax(),
                        np.max(np.abs(now - old)),
                        np.linalg.norm(now - old) / np.linalg.norm(old),
                    ],
                )
            )
        )
Path("replay.tsv").write_text("\n".join(replay) + "\n")
tails = ["job\tword\targmax\trank_london\trank_chicago\tlondon_minus_chicago"]
for key in jobs:
    if len(key) != 3 or key[1] not in "PT" or len(path(key)[0]) != 4:
        continue
    y = z(key, 3)
    if string(path(key)[0][:3]) not in (" United Kingdom.", " United States."):
        continue
    ranks = [int((y > y[i]).sum()) + 1 for i in [5860, 10561]]
    tails.append(
        "\t".join(
            map(
                str,
                [
                    key,
                    json.dumps(string(path(key)[0][:3])),
                    json.dumps(string(path(key)[0][3:])),
                    *ranks,
                    round(y[5860] - y[10561], 4),
                ],
            )
        )
    )
Path("names.tsv").write_text("\n".join(tails) + "\n")
# 2x2 design. Signed contrast toward the donor at the shared United token.
effects = [
    "receiver\tbase\tK\tV\tI\tK_minus_base\tV_minus_base\tinteraction\tI_minus_V"
]
for r in range(2):
    vec = [z(m + "P" + str(r), 1) for m in "BKVI"]
    assert all(path(m + "P" + str(r))[0][0] == 3640 for m in "BKVI")
    b, k, v, i = [(a[4184] - a[15305]) * (1 - 2 * r) for a in vec]
    effects.append(
        "\t".join(
            [str(r)]
            + [f"{x:.6f}" for x in (b, k, v, i, k - b, v - b, i - k - v + b, i - v)]
        )
    )
Path("factorial.tsv").write_text("\n".join(effects) + "\n")
