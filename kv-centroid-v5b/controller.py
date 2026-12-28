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
cities = ["Liverpool", "Minneapolis"]
Q = dict(
    P=(". Country:", 4),
    T=(". Sovereign state:", 4),
    R=(". The river that flows through this city is the", 4),
    H=(". IATA airport code:", 3),
    N=(". Its name starts with the letter", 2),
)


def derive():
    donors = [read((archive / f"run/donor{i}_0.kv").read_bytes(), 5) for i in range(4)]
    assert all(pack(d, 4) == pack(donors[0], 4) for d in donors)
    d = {}
    pseudo = {}
    for key in donors[0]:
        if key[0] < 12:
            continue
        a, b, c, e = [x[key][4] for x in donors]
        d[key] = ((c + e) - (a + b)) / 2
        if key[1] == "V":
            wrong = ((a + c) - (b + e)) / 2
            pseudo[key] = wrong * np.float32(
                np.linalg.norm(d[key].astype(float))
                / np.linalg.norm(wrong.astype(float))
            )
    assert (
        b"".join(x.tobytes() for x in d.values())
        == (archive / "direction.f32").read_bytes()
    )
    return donors[0], d, pseudo


extra = [
    "Bristol",
    "Leeds",
    "Cardiff",
    "Sheffield",
    "Brighton",
    "Southampton",
    "Dallas",
    "Denver",
    "Houston",
    "Portland",
    "Miami",
    "Atlanta",
]


def directions(old, new):
    donors = [read((archive / f"run/donor{i}_0.kv").read_bytes(), 5) for i in range(4)]
    pool = donors[:2] + new[:6] + donors[2:] + new[6:]
    assert len(pool) == 16
    fields = [k for k in old if k[1] == "V"]
    base = np.concatenate([old[k] for k in fields])
    x = np.stack([np.concatenate([row[k][4] for k in fields]) for row in pool]).astype(
        np.float64
    )
    d = x[8:].mean(axis=0) - x[:8].mean(axis=0)
    z = x[::2].mean(axis=0) - x[1::2].mean(axis=0)
    norm = np.linalg.norm(base.astype(float))

    def split(v):
        vals = v.astype("<f4")
        return dict(
            zip(fields, np.split(vals, np.cumsum([len(old[k]) for k in fields])[:-1]))
        )

    return dict(
        V=split(base),
        E=split(d),
        A=split(d * (norm / np.linalg.norm(d))),
        W=split(-d),
        Z=split(z * (norm / np.linalg.norm(z))),
    )


def modify(parent, m, r, vectors):
    h = {k: a.copy() for k, a in parent.items()}
    if m == "B":
        return h
    for key, v in vectors["V" if m == "zero" else m].items():
        h[key][4] += (0 if m == "zero" else 1 - 2 * r) * v
    return h


def plan():
    _, d, _ = derive()
    assert (
        b"".join(v.tobytes() for k, v in d.items() if k[1] == "V")
        == Path("D-values.f32").read_bytes()
    )
    for city in cities + extra:
        assert len(enc(" " + city)) == 1
        for s, _ in Q.values():
            assert enc("The city of " + city + s) == [818, 3207, 529] + enc(
                " " + city
            ) + enc(s)
    costs = {q: len(enc(s)) + f for q, (s, f) in Q.items()}
    cap = 15 + 8 * sum(costs.values()) + 4 * (costs["P"] + costs["T"])
    assert cap <= 521
    return dict(
        cities=cities, extra=extra, prefix="The city of", qs=Q, costs=costs, cap=cap
    )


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

    shared, d, pseudo = derive()
    extra_rows = [
        extend("extra" + str(i), {k: a[:4] for k, a in shared.items()}, " " + name)
        for i, name in enumerate(extra)
    ]
    vectors = directions(d, extra_rows)
    for m, delta in vectors.items():
        with (out / (m + ".direction")).open("xb") as f:
            f.write(b"".join(v.tobytes() for v in delta.values()))
    stems = [
        extend("city" + str(r), {k: a[:4] for k, a in shared.items()}, " " + name)
        for r, name in enumerate(cities)
    ]
    for m in "BVEAWZ":
        for r, stem in enumerate(stems):
            h = modify(stem, m, r, vectors)
            for q in "PTRHN" if m in "BVEA" else "PT":
                s, f = Q[q]
                job(m + q + str(r), h, 5, enc(s), f)
            if m == "B" and r == 0:
                job("zero", modify(stem, "zero", r, vectors), 5, enc("."), 0)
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
