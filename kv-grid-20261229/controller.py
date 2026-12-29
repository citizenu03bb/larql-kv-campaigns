import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

assert __debug__

MODEL = Path(open("model.sha256").readline().split()[1]).parent
TOK = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
OUT = Path("run")

CITIES = ["Glasgow", "Philadelphia", "Liverpool", "Minneapolis", "Newcastle", "Cincinnati"]
# City index r: even is British (push added), odd is American (push subtracted). Swap partner is r ^ 1.
NATIVE = [Path(p) / "run" for p in ("../kv-direction-v5", "../kv-centroid-v5b", "../kv-reflection-v5c")]
DIRECTION = Path("../kv-selectivity-v4/direction.f32")
Q = dict(
    P=(". Country:", 4),
    R=(". The river that flows through this city is the", 4),
    H=(". IATA airport code:", 3),
)


def enc(s):
    return TOK.encode(s, add_special_tokens=False).ids


def decode(ids):
    return TOK.decode(ids, skip_special_tokens=False)


def read_kv(b, n):
    i = 0
    d = {}
    for l in range(24):
        c = 1024 if l % 6 == 5 else 512
        for k in "KV":
            assert struct.unpack_from("<II", b, i) == (l, c)
            i += 8
            a = np.frombuffer(b, "<f4", n * c, i).reshape(n, c)
            assert np.isfinite(a).all()
            d[l, k] = a
            i += 4 * n * c
    assert i == len(b)
    return d


def pack_kv(d, n):
    return b"".join(
        struct.pack("<II", l, a.shape[1]) + a[:n].tobytes() for (l, k), a in d.items()
    )


def native(r):
    return read_kv((NATIVE[r // 2] / f"BP{r % 2}.input").read_bytes(), 5)


def direction():
    """V4's push: keys and values, layers 12 to 23, American minus British."""
    raw = np.fromfile(DIRECTION, "<f4")
    pos, d = 0, {}
    for l in range(12, 24):
        c = 1024 if l % 6 == 5 else 512
        for k in "KV":
            d[l, k] = raw[pos : pos + c]
            pos += c
    assert pos == len(raw) and np.isfinite(raw).all()
    return d


def patch(m, r):
    h = {k: a.copy() for k, a in native(r).items()}
    if m == "I":
        other = native(r ^ 1)
        for l in range(12, 24):
            for k in "KV":
                h[l, k][4] = other[l, k][4]
    else:
        assert m == "D"
        for key, a in direction().items():
            h[key][4] += a if r % 2 == 0 else -a
    return h


def design():
    return [("I", r) for r in range(6)] + [("D", r) for r in range(2, 6)]


def plan():
    for c in CITIES:
        assert len(enc(" " + c)) == 1
    cost = {k: len(enc(s)) + f for k, (s, f) in Q.items()}
    cap = 1 + len(design()) * sum(cost.values())
    assert cap <= 521
    return dict(cities=CITIES, qs=Q, cost=cost, design=design(), cap=cap)


def main():
    spec = plan()
    assert json.dumps(spec) == json.dumps(json.load(open("plan.json")))
    proc = subprocess.Popen(
        ["../kv-selectivity-v4/kv", str(MODEL), "run"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    used = 0

    def job(name, d, n, ids, free):
        nonlocal used
        b = pack_kv(d, n)
        with (OUT / (name + ".input")).open("xb") as f:
            f.write(b)
        req = dict(name=name, n=n, ids=ids, free=free)
        print(json.dumps(req), file=proc.stdin, flush=True)
        key, count = json.loads(proc.stdout.readline())
        assert name == key and len(ids) <= count <= len(ids) + free
        used += count
        assert used <= spec["cap"]
        seq, leads = [], []
        for i in range(len(ids) - 1, count):
            z = np.fromfile(OUT / f"{name}_{i}.f32", "<f4")
            assert z.shape == (262144,) and np.isfinite(z).all()
            seq.append(int(z.argmax()))
            leads.append(float(z.max() - np.partition(z, -2)[-2]))
        assert count == len(ids) + free or seq[-1] in (1, 106)
        with (OUT / "jobs.jsonl").open("a") as f:
            print(json.dumps(dict(**req, count=count, seq=seq, leads=leads)), file=f)
        print(name, used, repr(decode(seq)), flush=True)
        return seq, leads

    job("zero", native(0), 5, enc("."), 0)
    for ext in ["kv", "f32"]:
        assert (OUT / f"zero_0.{ext}").read_bytes() == (
            NATIVE[0] / f"BP0_0.{ext}"
        ).read_bytes()
    for m, r in design():
        h = patch(m, r)
        for q, (s, f) in Q.items():
            job(f"{m}_{q}{r}", h, 5, enc(s), f)
    proc.stdin.close()
    assert proc.wait() == 0
    print("done", used)


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        main()
    else:
        print(json.dumps(plan(), indent=2))
