"""KV continuation, a single budgeted phase. The worker only evaluates explicit commands."""

import csv
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

import numpy as np

if not __debug__:
    raise RuntimeError("assertions required")

FORMS = ("F1", "F2")
MODEL = "/mnt/models/larql-vindexes/gemma-4-e4b-upstream-20260811-q4k.vindex"


def load_cache(path, rows):
    data = path.read_bytes()
    offset = 0
    parts = []
    for layer in range(24):
        width = 1024 if layer % 6 == 5 else 512
        for kind in ("K", "V"):
            assert struct.unpack_from("<II", data, offset) == (layer, width)
            offset += 8
            a = np.frombuffer(data, "<f4", rows * width, offset).reshape(rows, width)
            assert np.isfinite(a).all()
            parts.append(a)
            offset += rows * width * 4
    assert offset == len(data)
    return np.concatenate(parts, axis=1)


def identical(x, y):
    return np.array_equal(x.view("<u4"), y.view("<u4"))


def margin(z, g):
    return float(z[g]) - max(
        float(z[:g].max(initial=-np.inf)), float(z[g + 1 :].max(initial=-np.inf))
    )


def classify(u, v, ba, ab, a, b):
    if abs(1 - u - v) > 0.25:
        return None
    if abs(u - 1) <= 0.25 and abs(v) <= 0.25 and margin(ba, b) >= 0.25 and margin(ab, a) >= 0.25:
        return "S"
    if abs(v - 1) <= 0.25 and abs(u) <= 0.25 and margin(ba, a) >= 0.25 and margin(ab, b) >= 0.25:
        return "P"
    return None


def run(phase, exchange):
    assert phase in ("D", "Q")
    path = Path(phase)
    table = {
        (r["form"], r["role"]): r
        for r in json.loads(Path("inputs.json").read_text())
        if r["phase"] == phase
    }
    budget = {
        r["order"]: int(r["total_max"])
        for r in csv.DictReader(Path("budget.tsv").read_text().splitlines(), delimiter="\t")
        if r["phase"] == phase
    }
    assert list(budget.values()) == [6, 6, 2, 2, 4, 4, 4, 8, 4, 16]
    spent = dict.fromkeys(budget, 0)
    logits, kv, tops = {}, {}, {}
    forms = {}
    factors = {}

    def event(row):
        with (path / "trace.jsonl").open("a") as log:
            print(json.dumps(dict(row, time_ns=time.time_ns())), file=log, flush=True)
            os.fsync(log.fileno())

    (path / "trace.jsonl").touch(exist_ok=False)

    def call(name, form, **kwargs):
        line = name[:2]
        assert name not in tops and spent[line] < budget[line] and sum(spent.values()) < 56
        assert all(spent[l] == budget[l] for l in budget if l < line)
        cmd = dict(name=name, form=form, **kwargs)
        pre = cmd["op"] == "prefill"
        if pre:
            n = len(table[form, cmd["role"]]["ids"])
        else:
            parent = kv[cmd["base"]]
            n = cmd["pos"] + 1
            assert len(parent) == n - 1 and n <= 512
        spent[line] += 1
        event(dict(event="start", cmd=cmd))
        exchange(cmd)
        z = np.fromfile(path / (name + ".f32"), dtype="<f4")
        assert z.shape == (262144,) and np.isfinite(z).all()
        post = load_cache(path / (name + ".kv"), n)
        if not pre:
            before = load_cache(path / (name + ".before.kv"), n - 1)
            want = parent.copy()
            if cmd["s"] is not None:
                r = table[form, "A"]
                i, j = r["i"], r["j"]
                want[i:j] = kv[cmd["s"]][i:j]
                want[j:] = kv[cmd["p"]][j:]
            assert identical(want, before) and identical(before, post[:-1])
            if line in ("05", "06"):
                other = "02" + name[2:]
                assert identical(z, logits[other]) and identical(post, kv[other])
        kv[name], logits[name], tops[name] = post, z, int(z.argmax())
        event(dict(event="done", name=name, top=tops[name]))
        return z

    def finish(verdict):
        p = spent["01"] + spent["03"]
        return dict(
            verdict=verdict,
            calls=sum(spent.values()),
            prefills=p,
            decodes=sum(spent.values()) - p,
            spent=spent,
            tops=tops,
            forms=forms,
            factors=factors,
        )

    def pref(form, role):
        return ("03" if role in ("U", "N") else "01") + "_" + form + "_" + role

    def step(line, f, arm, recv, copy=False):
        first = table[f, recv]["t"]
        base = pref(f, recv)
        return call(
            line + "_" + f + "_" + arm,
            f,
            op="step",
            base=base,
            token=first,
            pos=len(kv[base]),
            s=pref(f, arm[0]) if copy else None,
            p=pref(f, arm[1]) if copy else None,
        )

    def valid_pair(f, x, y):
        left, right = kv[pref(f, x)], kv[pref(f, y)]
        r = table[f, x]
        i, j = r["i"], r["j"]
        assert identical(left[:i], right[:i])
        s = not np.array_equal(left[i:j], right[i:j])
        p = not np.array_equal(left[j:], right[j:])
        factors[f + x + y] = [s, p]
        return s and p

    t1_ok = True
    for f in FORMS:
        for role in "ABC":
            z = call(pref(f, role), f, op="prefill", role=role)
            t1_ok &= margin(z, table[f, role]["t"]) >= 0.10
    if not t1_ok:
        return finish("STOP_T1")

    t2_ok = True
    for f in FORMS:
        a, b = [table[f, r]["target"][1] for r in "AB"]
        for role in "ABC":
            z = step("02", f, role * 2, role)
            t2_ok &= margin(z, table[f, role]["target"][1]) >= 0.25
        za, zb = [logits["02_" + f + "_" + r * 2] for r in "AB"]
        ma, mb = [float(z[b]) - float(z[a]) for z in (za, zb)]
        forms[f] = dict(a=a, b=b, ma=ma, mb=mb)
        t2_ok &= mb - ma >= 2
    if not t2_ok:
        return finish("STOP_T2")

    for f, role in [("F1", "U"), ("N", "N")]:
        call(pref(f, role), f, op="prefill", role=role)
    if margin(logits["03_F1_U"], table["F1", "U"]["target"][0]) <= 0:
        return finish("STOP_U")
    step("04", "F1", "UU", "U")
    step("04", "N", "N", "N")
    differences = [
        valid_pair(f, x, y)
        for f in FORMS
        for x, y in ("AB", "AC", "BC", "AU", "BU")
        if (f, y) in table
    ]
    if not all(differences):
        return finish("STOP_FACTEUR")
    for f in FORMS:
        for r in "AB":
            step("05", f, r * 2, r, True)
    for f in FORMS:
        step("06", f, "BB", "A", True)
        step("06", f, "AA", "B", True)
    for f in FORMS:
        for arm in ("BA", "AB"):
            step("07", f, arm, "A", True)
    specific = True
    for line, donor, ff in [("08", "C", FORMS), ("09", "U", ["F1"])]:
        for f in ff:
            for r, opposite in [("A", "B"), ("B", "A")]:
                for arm in (donor + r, r + donor):
                    z = step(line, f, arm, r, True)
                    specific &= margin(z, table[f, opposite]["target"][1]) < 0
    for f in FORMS:
        for arm in ("AA", "BB", "BA", "AB"):
            base = ("02" if arm[0] == arm[1] else "07") + "_" + f + "_" + arm
            for index in (1, 2):
                if tops[base] in (1, 106):
                    break
                name = "10_" + f + "_" + arm + "_" + str(index)
                call(
                    name,
                    f,
                    op="step",
                    base=base,
                    token=tops[base],
                    pos=len(kv[base]),
                    s=None,
                    p=None,
                )
                base = name
    for f, data in forms.items():
        a, b, ma, mb = [data[k] for k in ("a", "b", "ma", "mb")]
        ba, ab = [logits["07_" + f + "_" + arm] for arm in ("BA", "AB")]
        u, v = [(float(z[b]) - float(z[a]) - ma) / (mb - ma) for z in (ba, ab)]
        data.update(u=u, v=v, w=1 - u - v, h=classify(u, v, ba, ab, a, b))
    h = forms["F1"]["h"]
    if not specific:
        return finish("NON_SPECIFIQUE")
    if h is None or h != forms["F2"]["h"]:
        return finish("SANS_DOMINANCE_STABLE")
    return finish("DOMINANCE_" + h)


if __name__ == "__main__":
    phase = sys.argv[1]
    assert phase in ("D", "Q") and Path(phase, "permission").is_file()
    if phase == "Q":
        assert json.loads(Path("D/verified.json").read_text())["verdict"] in (
            "DOMINANCE_S",
            "DOMINANCE_P",
        )
    binary = Path("build/release/examples/kv_continuation").resolve()
    with subprocess.Popen(
        [binary, MODEL, phase], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
    ) as proc:

        def exchange(cmd):
            print(json.dumps(cmd), file=proc.stdin, flush=True)
            ack = json.loads(proc.stdout.readline())
            assert ack["ok"] is True and ack["name"] == cmd["name"], ack

        result = run(phase, exchange)
        proc.stdin.close()
        assert proc.wait() == 0
    with Path(phase, "decision.json").open("x") as out:
        json.dump(result, out, indent=2)
    print(phase, result["verdict"], result["calls"])
