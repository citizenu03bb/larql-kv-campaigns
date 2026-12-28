"""Offline reflection. Takes only the receiver stem and the fixed fitted axis."""

from pathlib import Path
import argparse, hashlib, struct
import numpy as np

here = Path(__file__).resolve().parent


def parameters():
    b = (here / "axis.f64").read_bytes()
    digest = next(
        s.split()[0]
        for s in (here / "freeze.sha256").read_text().splitlines()
        if s.endswith("  axis.f64")
    )
    if hashlib.sha256(b).hexdigest() != digest:
        raise ValueError("digest")
    return np.frombuffer(b, "<f8").reshape(4, 7168)


def reflect(data, method="M"):
    b = bytearray(data)
    views = []
    p = 0
    for l in range(24):
        cols = 1024 if l % 6 == 5 else 512
        for k in "KV":
            if b[p : p + 8] != struct.pack("<II", l, cols):
                raise ValueError("layout")
            a = np.frombuffer(b, "<f4", 5 * cols, p + 8).reshape(5, cols)
            if not np.isfinite(a).all():
                raise ValueError("nonfinite")
            if k == "V" and l >= 12:
                views.append(a[-1])
            p += 8 + 20 * cols
    if len(b) != p:
        raise ValueError("size")
    mid, n, e, z = parameters()

    def scalar():
        row = np.concatenate(views).astype(float)
        return ((row - mid) @ n) / (n @ n)

    t = scalar()
    d = {
        "M": -2 * t * n,
        "C": (-np.sign(t) * 0.5 - t) * n,
        "E": -np.sign(t) * e,
        "W": 2 * t * n,
        "Z": -np.sign(t) * np.linalg.norm(-2 * t * n) * z,
    }[method]
    i = 0
    for v in views:
        v += d[i : i + len(v)].astype("<f4")
        if not np.isfinite(v).all():
            raise ValueError("overflow")
        i += len(v)
    return bytes(b), t, scalar()


def verify():
    count = 0
    for r in range(2):
        b = (here / f"run/city{r}_0.kv").read_bytes()
        for m in "MCEWZ":
            value, pre, post = reflect(b, m)
            for q in "PT" if m in "WZ" else "PTRHN":
                if value != (here / f"run/{m}{q}{r}.input").read_bytes():
                    raise ValueError((m, q, r))
                count += 1
    print(count, "exact inputs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify")
    s = sub.add_parser("apply")
    s.add_argument("input", type=Path)
    s.add_argument("output", type=Path)
    s.add_argument("--method", choices=["M", "C", "E"], default="M")
    args = p.parse_args()
    if args.cmd == "verify":
        verify()
    else:
        value, t, post = reflect(args.input.read_bytes(), args.method)
        with args.output.open("xb") as f:
            f.write(value)
        print("coordinate", t, "->", post)
