"""Offline-only. Apply the fixed direction to a five-position V4-compatible cache."""

from pathlib import Path
import argparse, struct, hashlib
import numpy as np

here = Path(__file__).resolve().parent


def direction():
    key = "D-values.f32"
    expected = next(
        s.split()[0]
        for s in (here / "freeze.sha256").read_text().splitlines()
        if s.split()[1] == key
    )
    b = (here / key).read_bytes()
    if len(b) != 28672 or hashlib.sha256(b).hexdigest() != expected:
        raise ValueError("invalid direction")
    return np.frombuffer(b, "<f4")


def apply(b, sign, normalize=False):
    if sign not in (1, -1):
        raise ValueError("bad sign")
    data = bytearray(b)
    pos = i = 0
    d = direction()
    for l in range(24):
        cols = 1024 if l % 6 == 5 else 512
        for k in "KV":
            if data[pos : pos + 8] != struct.pack("<II", l, cols):
                raise ValueError("layout")
            a = np.frombuffer(data, "<f4", 5 * cols, pos + 8).reshape(5, cols)
            if not np.isfinite(a).all():
                raise ValueError("nonfinite")
            if k == "V" and l >= 12:
                before = a[-1].copy()
                a[-1] += d[i : i + cols] * sign
                i += cols
                if normalize:
                    for x, y in zip(np.split(before, 2), np.split(a[-1], 2)):
                        if not np.linalg.norm(y.astype(float)):
                            raise ValueError("zero norm")
                        y *= np.float32(
                            np.linalg.norm(x.astype(float))
                            / np.linalg.norm(y.astype(float))
                        )
                if not np.isfinite(a[-1]).all():
                    raise ValueError("overflow")
            pos += 8 + 5 * cols * 4
    if pos != len(data) or i != len(d):
        raise ValueError("trailing bytes")
    return bytes(data)


def verify():
    count = 0
    for r in (0, 1):
        b = (here / f"run/city{r}_0.kv").read_bytes()
        for m in "VFW":
            value = apply(b, (1 - 2 * r) * (-1 if m == "W" else 1), m == "F")
            for q in "PT" if m == "W" else "PTRHN":
                if value != (here / f"run/{m}{q}{r}.input").read_bytes():
                    raise ValueError((m, q, r))
                count += 1
    print(count, "matching inputs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify")
    s = sub.add_parser("apply")
    s.add_argument("direction", choices=["US", "UK"])
    s.add_argument("input", type=Path)
    s.add_argument("output", type=Path)
    s.add_argument("--normalize", action="store_true")
    a = p.parse_args()
    if a.cmd == "verify":
        verify()
    else:
        value = apply(
            a.input.read_bytes(), 1 if a.direction == "US" else -1, a.normalize
        )
        with a.output.open("xb") as f:
            f.write(value)
