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
Q = dict(
    P=(" is in the", 3),
    T=(" is located in the", 3),
    R=(". The river that flows through this city is the", 3),
    H=(". The city's busiest airport is", 4),
    N=(". The first letter of its name is", 1),
)
country = [enc(" United Kingdom"), enc(" United States")]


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


def mix(a, b, m, delta=None):
    d = {k: v.copy() for k, v in a.items()}
    for (l, k), v in d.items():
        if m == "X" or l >= 12 and m in ("I", k):
            v[4] = b[l, k][4]
        if l >= 12 and m in ("D", "W"):
            v[4] += delta[l, k] if m == "D" else -delta[l, k]
    return d


def parents():
    p = [read((v3 / f"G1_{s}.kv").read_bytes(), 8) for s in "AB"]
    for r in range(2):
        assert pack(mix(p[r], p[1 - r], "X"), 5) == pack(p[1 - r], 5)
        assert (
            pack(mix(p[r], p[1 - r], "I"), 8)
            == (v3 / ("G1_I" + ("BA", "AB")[r] + ".before.kv")).read_bytes()
        )
        assert [
            int(np.fromfile(v3 / ("G1_" + "AB"[r] + ".f32"), "<f4").argmax())
        ] == enc(" United")
    return p


cities = [" Manchester", " Edinburgh", " Boston", " Seattle"]


def target(ids, leads, r):
    return ids[:2] == country[r] and leads[0] >= 0.1 and leads[1] >= 0.25


def plan():
    parents()
    for city in [" London", " Chicago"] + cities:
        assert len(enc(city)) == 1
        for q, (s, f) in Q.items():
            assert [2] + enc("The city of" + city + s) == [2, 818, 3207, 529] + enc(
                city
            ) + enc(s)
    costs = {q: len(enc(s)) + f for q, (s, f) in Q.items()}
    cap = (
        2 * 5 * sum(costs.values())
        + 2 * costs["P"]
        + 4
        + 4 * 3
        + 2 * sum(1 + Q[q][1] for q in "RHN")
        + 1
    )
    return dict(costs=costs, cap=cap, questions=Q, cities=cities, country=country)


def main():
    spec = plan()
    assert json.dumps(spec) == json.dumps(json.load(open("plan.json")))
    p = parents()
    proc = subprocess.Popen(
        ["./kv", str(model), "run"],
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

    def ask(m, q, r, d):
        s, f = Q[q]
        return job(m + q + str(r), d, 5, enc(s), f)

    def cache(key, i, n):
        return read((out / f"{key}_{i}.kv").read_bytes(), n)

    base = {}
    for q in Q:
        for r in (0, 1):
            base[q, r] = ask("B", q, r, p[r])
    job("self", mix(p[0], p[0], "I"), 5, enc(" is"), 0)
    for ext in ("kv", "f32"):
        assert (out / ("self_0." + ext)).read_bytes() == (
            out / ("BP0_0." + ext)
        ).read_bytes()
    for r in (0, 1):
        t = int(np.fromfile(v3 / ("G1_" + "AB"[r] + ".f32"), "<f4").argmax())
        for m in "BL":
            job(
                "late" + m + str(r),
                p[r] if m == "B" else mix(p[r], p[1 - r], "I"),
                8,
                [t],
                2,
            )
        for q in "RHN":
            s, f = Q[q]
            ids = enc(s)
            n = 4 + len(ids)
            d = cache("B" + q + str(r), len(ids) - 2, n)
            job("L" + q + str(r), mix(d, p[1 - r], "I"), n, ids[-1:], f)
    delta = [None, None]
    for m in "IKVD":
        if m == "D":
            donors = []
            for j, city in enumerate(cities):
                job("donor" + str(j), p[0], 4, enc(city), 0)
                donors.append(cache("donor" + str(j), 0, 5))
            delta[0] = {
                k: (
                    (donors[2][k][4] + donors[3][k][4])
                    - (donors[0][k][4] + donors[1][k][4])
                )
                * 0.5
                for k in p[0]
            }
            delta[1] = {k: -v for k, v in delta[0].items()}
            for r in (0, 1):
                ask("W", "P", r, mix(p[r], None, "W", delta[r]))
        h = [mix(p[r], None if m == "D" else p[1 - r], m, delta[r]) for r in (0, 1)]
        results = [ask(m, "P", r, h[r]) for r in (0, 1)]
        if m == "I" or all(
            target(*base["P", r], r) and target(*results[r], 1 - r) for r in (0, 1)
        ):
            for q in "TRHN":
                for r in (0, 1):
                    ask(m, q, r, h[r])
    proc.stdin.close()
    assert proc.wait() == 0
    print("done", used)


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        main()
    else:
        print(json.dumps(plan(), indent=2))
