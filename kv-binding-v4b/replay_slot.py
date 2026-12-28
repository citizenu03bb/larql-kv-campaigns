"""Offline demo on the two frozen declarations. No model or target question needed."""

import argparse, hashlib, struct
from pathlib import Path

here = Path(__file__).resolve().parent


def checked(path):
    relative = str(path.relative_to(here))
    hashes = {
        p: h
        for h, p in (
            s.split(maxsplit=1) for s in (here / "run.sha256").read_text().splitlines()
        )
    }
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != hashes[relative]:
        raise ValueError(relative)
    return data


def splice(c, x, mode):
    if mode not in ("I", "V"):
        raise ValueError(mode)
    # BOS + 9 tokens + element + is + symbol
    n = 13
    out = bytearray(c)
    offset = 0
    for l in range(24):
        cols = 1024 if l % 6 == 5 else 512
        for k in ("K", "V"):
            start = offset + 8 + (n - 1) * cols * 4
            end = start + cols * 4
            if c[offset:start] != x[offset:start] or c[
                offset : offset + 8
            ] != struct.pack("<II", l, cols):
                raise ValueError("prefix")
            if l >= 12 and mode in (k, "I"):
                out[start:end] = x[start:end]
            offset = end
    if offset != len(c) or offset != len(x):
        raise ValueError("length")
    return bytes(out)


def build(element, symbol, mode):
    r = {("gold", "Ag"): 0, ("silver", "Au"): 1}[element, symbol]
    c, x = [checked(here / f"run/slot{r}{j}_0.kv") for j in (r, 1 - r)]
    return splice(c, x, mode)


def verify():
    for i, (name, sym) in enumerate([("gold", "Ag"), ("silver", "Au")]):
        for m in "IV":
            b = build(name, sym, m)
            assert b == checked(here / f"run/rest{m}{i}.input")
    print("4/4 exact slot inputs")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit(2)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("verify")
    s = sub.add_parser("apply")
    s.add_argument("declaration", choices=["gold=Ag", "silver=Au"])
    s.add_argument("mode", choices=["I", "V"])
    s.add_argument("output", type=Path)
    args = p.parse_args()
    if args.command == "verify":
        verify()
    else:
        value = build(*args.declaration.split("="), args.mode)
        with args.output.open("xb") as f:
            f.write(value)
