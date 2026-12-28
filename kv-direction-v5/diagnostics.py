"""Descriptive post-freeze readouts. Only compare probabilities on identical histories."""

import json
from pathlib import Path
import numpy as np
from audit import string, root, ids

jobs = {
    j["name"]: j
    for j in map(json.loads, (root / "jobs.jsonl").read_text().splitlines())
}


def logit(k, i):
    return np.fromfile(root / f"{k}_{len(jobs[k]['ids']) - 1 + i}.f32", "<f4").astype(
        float
    )


def js(a, b):
    x = a - np.logaddexp.reduce(a)
    y = b - np.logaddexp.reduce(b)
    m = np.logaddexp(x, y) - np.log(2)
    return 0.5 * (np.exp(x) @ (x - m) + np.exp(y) @ (y - m))


def token(z):
    return json.dumps(string([int(z.argmax())]), ensure_ascii=False)


def main():
    lines = [
        "job\tstep\tshared\tref_next\tother_next\tobserved_next\tref_gap\tother_gap\tobserved_gap\tfraction\tjs_vs_receiver\tjs_vs_other"
    ]
    for q in "PTRHN":
        keys = ["B" + q + str(r) for r in range(2)]
        left, right = [jobs[k]["seq"] for k in keys]
        idx = next((i for i, (l, r) in enumerate(zip(left, right)) if l != r), None)
        if idx is None:
            continue
        for r in range(2):
            a = logit(keys[r], idx)
            b = logit(keys[1 - r], idx)
            for m in "VDKWZF":
                key = m + q + str(r)
                if key not in jobs:
                    continue
                seq = jobs[key]["seq"]
                if seq[:idx] != left[:idx] or len(seq) <= idx:
                    continue
                c = logit(key, idx)
                gaps = [z[b.argmax()] - z[a.argmax()] for z in [a, b, c]]
                f = (gaps[2] - gaps[0]) / (gaps[1] - gaps[0])
                lines.append(
                    "\t".join(
                        map(
                            str,
                            [
                                key,
                                idx,
                                json.dumps(string(left[:idx])),
                                token(a),
                                token(b),
                                token(c),
                                *[round(v, 5) for v in [*gaps, f, js(a, c), js(b, c)]],
                            ],
                        )
                    )
                )
    Path("contrast.tsv").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
