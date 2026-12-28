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


stem = "The chemical element"
prefix = "In this fictional world, the chemical symbol for"
names = [" gold", " silver", " copper"]
symbols = [" Au", " Ag", " Cu"]
qs = dict(
    P=(" has the chemical symbol", 2),
    T=(" is represented by the symbol", 2),
    N=(" has atomic number", 4),
    M=(" has an atomic mass of approximately", 5),
)


def patch(base, source, m):
    d = {k: v.copy() for k, v in base.items()}
    for (l, k), v in d.items():
        if l >= 12 and (m == "I" or m == k):
            v[-1] = source[l, k][-1]
    return d


def plan():
    a = len(enc(prefix))
    s = len(enc(stem))
    t = len(enc(". The chemical element"))
    for name in names:
        for sym in symbols:
            for q, _ in qs.values():
                assert len(enc(name)) == len(enc(sym)) == 1
                assert enc(
                    prefix + name + " is" + sym + ". The chemical element" + name + q
                ) == enc(prefix) + enc(name) + enc(" is") + enc(sym) + enc(
                    ". The chemical element"
                ) + enc(name) + enc(q)
                assert enc(stem + name + q) == enc(stem) + enc(name) + enc(q)
    costs = {k: len(enc(q)) + f for k, (q, f) in qs.items()}
    setup = s + 2 + a + 2 * (2 + 2) + 8 * t + 8 * 2 + 1
    cap = setup + 12 * sum(costs.values()) + 8 * costs["P"]
    assert cap <= 521
    return dict(
        prefix=prefix,
        stem=stem,
        names=names,
        symbols=symbols,
        qs=qs,
        costs=costs,
        setup=setup,
        cap=cap,
    )


def passes(j, r):
    return j[0][0] == enc(symbols[r])[0] and j[1][0] >= 0.25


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

    def ask(m, q, r, d):
        s, f = qs[q]
        return job(m + q + str(r), d, len(d[0, "K"]), enc(s), f)

    bos = {k: v[:1] for k, v in read((v3 / "G1_A.kv").read_bytes(), 8).items()}
    common = extend("bare", bos, stem)
    natural = [extend("subject" + str(r), common, names[r]) for r in range(2)]

    def test(m, states, always):
        results = [ask(m, "P", r, states[r]) for r in range(2)]
        if always or all(passes(results[r], 1 - r) for r in range(2)):
            for q in "TNM":
                for r in range(2):
                    ask(m, q, r, states[r])

    test("B", natural, True)
    test("J", [patch(natural[r], natural[1 - r], "I") for r in range(2)], True)
    front = extend("front", bos, prefix)
    slots = []
    for r in range(2):
        header = extend("header" + str(r), front, names[r] + " is")
        slots.append(
            [extend("slot" + str(r) + str(j), header, symbols[j]) for j in range(2)]
        )
    for m in "CXIV":
        states = []
        for r in range(2):
            c, x = slots[r][r], slots[r][1 - r]
            d = c if m == "C" else x if m == "X" else patch(c, x, m)
            a = extend("rest" + m + str(r), d, ". The chemical element")
            if m == "C" and r == 0:
                job("self", patch(c, c, "I"), len(c[0, "K"]), enc("."), 0)
                for ext in ["kv", "f32"]:
                    assert (out / ("self_0." + ext)).read_bytes() == (
                        out / ("restC0_0." + ext)
                    ).read_bytes()
            states.append(extend("owner" + m + str(r), a, names[r]))
            other = extend("other" + m + str(r), a, names[2])
            job(
                m + "U" + str(r), other, len(other[0, "K"]), enc(qs["P"][0]), qs["P"][1]
            )
        test(m, states, m in "CX")
    proc.stdin.close()
    assert proc.wait() == 0
    print("done", used)


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        main()
    else:
        print(json.dumps(plan(), indent=2))
