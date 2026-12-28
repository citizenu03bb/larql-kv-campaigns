import json, sys, subprocess, struct
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

assert __debug__
model = Path(open("model.sha256").readline().split()[1]).parent
tok = Tokenizer.from_file(str(model / "tokenizer.json"))


def enc(s):
    return tok.encode(s, add_special_tokens=False).ids


def decode(ids):
    return tok.decode(ids, skip_special_tokens=False)


v3 = Path("../kv-intersection-v3/run")
out = Path("run")


def read(b, n):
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


def pack(d, n):
    return b"".join(
        struct.pack("<II", l, a.shape[1]) + a[:n].tobytes() for (l, k), a in d.items()
    )


archive = Path("../kv-selectivity-v4")
cities = ["Newcastle", "Cincinnati"]
Q = dict(
    P=(". Country:", 4),
    T=(". Sovereign state:", 4),
    R=(". The river that flows through this city is the", 4),
    H=(". IATA airport code:", 3),
    N=(". Its name starts with the letter", 2),
)


def values(a):
    return np.concatenate([a[l, "V"][4] for l in range(12, 24)]).astype(float)


def reference():
    donors = [read((archive / f"run/donor{i}_0.kv").read_bytes(), 5) for i in range(4)]
    more = [
        read(Path(f"../kv-centroid-v5b/run/extra{i}_0.kv").read_bytes(), 5)
        for i in range(12)
    ]
    pool = donors[:2] + more[:6] + donors[2:] + more[6:]
    assert all(pack(p, 4) == pack(donors[0], 4) for p in pool)
    return donors[0], np.stack([values(p) for p in pool])


def fit(x):
    a = x[:8].mean(0)
    b = x[8:].mean(0)
    e = b - a
    residuals = x - np.repeat(np.stack([a, b]), 8, axis=0)
    q, r = np.linalg.qr(residuals[[*range(7), *range(8, 15)]].T, mode="reduced")
    assert np.linalg.matrix_rank(r) == 14
    n = e - q @ (q.T @ e)
    z = x[::2].mean(0) - x[1::2].mean(0)
    z /= np.linalg.norm(z)
    assert np.max(np.abs(residuals @ n)) < 1e-8
    return np.stack([(a + b) / 2, n, e, z])


def model_axis():
    return np.fromfile("axis.f64", "<f8").reshape(4, 7168)


def offsets(x, axis):
    mid, n, e, z = axis
    t = ((x - mid) @ n) / (n @ n)
    m = -2 * t * n
    return dict(
        M=m,
        C=(-0.5 * np.sign(t) - t) * n,
        E=-np.sign(t) * e,
        W=-m,
        Z=-np.sign(t) * np.linalg.norm(m) * z,
        zero=np.zeros_like(n),
    )


def modify(parent, m):
    h = {k: a.copy() for k, a in parent.items()}
    if m == "B":
        return h
    v = offsets(values(parent), model_axis())[m].astype("<f4")
    i = 0
    for l in range(12, 24):
        y = h[l, "V"][4]
        y += v[i : i + len(y)]
        i += len(y)
    assert i == 7168
    return h


def plan():
    _, x = reference()
    assert np.allclose(fit(x), model_axis(), atol=1e-11, rtol=0)
    for city in cities:
        assert len(enc(" " + city)) == 1
        for s, _ in Q.values():
            assert enc("The city of " + city + s) == [818, 3207, 529] + enc(
                " " + city
            ) + enc(s)
    costs = {q: len(enc(s)) + f for q, (s, f) in Q.items()}
    cap = 3 + 8 * sum(costs.values()) + 4 * (costs["P"] + costs["T"])
    assert cap == 439
    return dict(cities=cities, prefix="The city of", qs=Q, costs=costs, cap=cap)


def main():
    spec = plan()
    assert json.dumps(spec) == json.dumps(json.load(open("plan.json")))
    proc = subprocess.Popen(
        ["../kv-selectivity-v4/kv", str(model), "run"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    used = 0

    def job(name, d, n, ids, free):
        nonlocal used
        b = pack(d, n)
        with (out / (name + ".input")).open("xb") as f:
            f.write(b)
        req = dict(name=name, n=n, ids=ids, free=free)
        print(json.dumps(req), file=proc.stdin, flush=True)
        key, count = json.loads(proc.stdout.readline())
        assert name == key and len(ids) <= count <= len(ids) + free
        used += count
        assert used <= spec["cap"]
        seq = []
        leads = []
        for i in range(len(ids) - 1, count):
            z = np.fromfile(out / f"{name}_{i}.f32", "<f4")
            assert z.shape == (262144,) and np.isfinite(z).all()
            seq.append(int(z.argmax()))
            leads.append(float(z.max() - np.partition(z, -2)[-2]))
        assert count == len(ids) + free or seq[-1] in (1, 106)
        with (out / "jobs.jsonl").open("a") as f:
            print(json.dumps(dict(**req, count=count, seq=seq, leads=leads)), file=f)
        print(name, used, repr(decode(seq)), flush=True)
        return seq, leads

    def extend(key, d, s):
        n = len(d[0, "K"])
        t = enc(s)
        job(key, d, n, t, 0)
        return read((out / f"{key}_{len(t) - 1}.kv").read_bytes(), n + len(t))

    shared, _ = reference()
    stems = [
        extend("city" + str(r), {k: a[:4] for k, a in shared.items()}, " " + name)
        for r, name in enumerate(cities)
    ]
    for m in "BMCEWZ":
        for r, stem in enumerate(stems):
            h = modify(stem, m)
            for q in "PTRHN" if m in "BMCE" else "PT":
                s, f = Q[q]
                job(m + q + str(r), h, 5, enc(s), f)
            if m == "B" and r == 0:
                job("zero", modify(stem, "zero"), 5, enc("."), 0)
                for ext in ["kv", "f32"]:
                    assert (out / ("zero_0." + ext)).read_bytes() == (
                        out / ("BP0_0." + ext)
                    ).read_bytes()
    proc.stdin.close()
    assert proc.wait() == 0
    print("done", used)


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        main()
    else:
        print(json.dumps(plan(), indent=2))
