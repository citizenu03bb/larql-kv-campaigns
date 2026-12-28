"""Export the fixed V4 direction or apply it to a compatible 5-row stem, offline."""

import argparse, hashlib, struct
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent


def index(b, n):
    pos = 0
    for l in range(24):
        cols = 1024 if l % 6 == 5 else 512
        for k in "KV":
            if struct.unpack_from("<II", b, pos) != (l, cols):
                raise ValueError("layout")
            a = np.frombuffer(b, dtype="<f4", count=cols * n, offset=pos + 8).reshape(
                n, cols
            )
            if not np.isfinite(a).all():
                raise ValueError("nonfinite")
            yield l, k, a
            pos += 8 + 4 * cols * n
    if len(b) != pos:
        raise ValueError("trailing bytes")


def export():
    def read(i):
        return {
            (l, k): a[4]
            for l, k, a in index((here / f"run/donor{i}_0.kv").read_bytes(), 5)
            if l >= 12
        }

    a, b, c, d = map(read, range(4))
    return b"".join(
        (((c[k] + d[k]) - (a[k] + b[k])) / 2).astype("<f4").tobytes() for k in a
    )


def patch(stem, delta, sign):
    if sign not in (-1, 1) or len(delta) != 57344:
        raise ValueError("direction")
    b = bytearray(stem)
    pos = 0
    for l, k, a in index(b, 5):
        if l >= 12:
            v = np.frombuffer(delta, "<f4", count=a.shape[1], offset=pos)
            a[4] += sign * v
            pos += v.nbytes
            if not np.isfinite(a[4]).all():
                raise ValueError("nonfinite")
    if pos != len(delta):
        raise ValueError("size")
    return bytes(b)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify")
    out = sub.add_parser("export")
    out.add_argument("file", type=Path)
    apply = sub.add_parser("apply")
    apply.add_argument("direction", choices=["US", "UK"])
    apply.add_argument("stem", type=Path)
    apply.add_argument("output", type=Path)
    args = ap.parse_args()
    if args.cmd == "export":
        with args.file.open("xb") as f:
            f.write(export())
        return
    data = (here / "direction.f32").read_bytes()
    if (
        hashlib.sha256(data).hexdigest()
        != (here / "direction.sha256").read_text().split()[0]
    ):
        raise ValueError("digest")
    if args.cmd == "apply":
        result = patch(
            args.stem.read_bytes(), data, 1 if args.direction == "US" else -1
        )
        with args.output.open("xb") as f:
            f.write(result)
        return
    assert __debug__ and data == export()
    count = 0
    for i in [0, 1]:
        stem = (here / f"run/BP{i}.input").read_bytes()
        for m in "DW":
            x = patch(stem, data, (1 - 2 * i) * (1 if m == "D" else -1))
            for q in "PTRHN" if m == "D" else "P":
                assert x == (here / f"run/{m}{q}{i}.input").read_bytes()
                count += 1
    print(count, "exact inputs, bytes:", len(data))


if __name__ == "__main__":
    main()
