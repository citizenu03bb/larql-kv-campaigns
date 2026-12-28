"""Reproduce the expanded-centroid intervention on an archived five-position stem."""

from pathlib import Path
import numpy as np
import hashlib, struct, argparse

here = Path(__file__).resolve().parent


def direction(m):
    if m not in ("E", "A", "V", "W", "Z"):
        raise ValueError("method")
    path = "run/" + m + ".direction"
    expected = next(
        s.split()[0]
        for s in (here / "run.sha256").read_text().splitlines()
        if s.split()[1] == path
    )
    data = (here / path).read_bytes()
    if len(data) != 28672 or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("invalid digest")
    return np.frombuffer(data, "<f4")


def transform(data, v, sign):
    if sign not in (1, -1) or v.shape != (7168,) or not np.isfinite(v).all():
        raise ValueError("direction")
    b = bytearray(data)
    pos = i = 0
    for l in range(24):
        cols = 1024 if l % 6 == 5 else 512
        for k in "KV":
            if b[pos : pos + 8] != struct.pack("<II", l, cols):
                raise ValueError("layout")
            x = np.frombuffer(b, "<f4", cols * 5, pos + 8).reshape(5, cols)
            if not np.isfinite(x).all():
                raise ValueError("nonfinite")
            if k == "V" and l >= 12:
                x[-1] += sign * v[i : i + cols]
                if not np.isfinite(x[-1]).all():
                    raise ValueError("overflow")
                i += cols
            pos += 8 + 20 * cols
    if pos != len(b) or i != 7168:
        raise ValueError("size")
    return bytes(b)


def verify():
    count = 0
    vectors = {k: direction(k) for k in "VEAWZ"}
    for m, d in vectors.items():
        for r in range(2):
            stem = (here / f"run/city{r}_0.kv").read_bytes()
            b = transform(stem, d, 1 - 2 * r)
            for q in "PT" if m in "WZ" else "PTRHN":
                if b != (here / f"run/{m}{q}{r}.input").read_bytes():
                    raise ValueError((m, q, r))
                count += 1
    print(count, "exact inputs")
    a = vectors["V"].astype(float)
    b = vectors["E"].astype(float)
    print(
        "V norm",
        np.linalg.norm(a),
        "E norm",
        np.linalg.norm(b),
        "cosine",
        (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify")
    s = sub.add_parser("apply")
    s.add_argument("method", choices=["V", "E", "A"])
    s.add_argument("direction", choices=["US", "UK"])
    s.add_argument("input", type=Path)
    s.add_argument("output", type=Path)
    a = p.parse_args()
    if a.cmd == "verify":
        verify()
    else:
        value = transform(
            a.input.read_bytes(), direction(a.method), 1 if a.direction == "US" else -1
        )
        with a.output.open("xb") as f:
            f.write(value)
