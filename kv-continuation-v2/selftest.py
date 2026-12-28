"""Model-free tests of raw KV evidence. Only disposable fixtures are written."""

import json
import shutil
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

import audit

ROOT = Path(__file__).resolve().parent
WIDTHS = (512, 512, 512, 512, 512, 1024) * 4


def save_cache(path, blocks):
    with path.open("xb") as stream:
        for index, m in enumerate(blocks):
            stream.write(struct.pack("<II", index // 2, m.shape[1]))
            stream.write(m.astype("<f4", copy=False).tobytes())


def generated(row):
    """Make every KV row depend on the causal prefix and absolute position."""
    for layer, width in enumerate(WIDTHS):
        for kv in (0, 1):
            m = np.arange(len(row["ids"]) * width, dtype="<f4").reshape(-1, width)
            m += (2 * layer + kv) * 32768
            m[row["i"] :] += (ord(row["role"]) - 64) * 1048576
            yield m


def swapped(r, base, s, p, cut=None, split=None):
    """Row provenance oracle, using a distinct construction for each kind of cut."""
    for index, (recipient, left, right) in enumerate(zip(base, s, p, strict=True)):
        i = r["i"]
        if split is not None:
            donor = (left, right)[int(index >= 2 * split)]
            yield np.vstack((recipient[:i], donor[i:]))
        else:
            j = r["j"] if cut is None else cut
            yield np.vstack((recipient[:i], left[i:j], right[j:]))


def append(blocks, token):
    for index, block in enumerate(blocks):
        yield np.vstack((block, np.full((1, block.shape[1]), token + index, dtype="<f4")))


def peak(winner, tie=None):
    z = np.full(262144, -5.0, dtype="<f4")
    z[winner] = 2.0
    if tie is not None:
        z[tie] = 2.0
    return z


def fixture(root):
    """Keep the six imports, and a synthetic Q2 subplan with all exchange types."""
    out = root / "run"
    out.mkdir(parents=True)
    old = root.parent / "kv-continuation-v1" / "D"
    old.mkdir(parents=True)
    arms = [
        "A",
        "B",
        "C",
        "AA",
        "BB",
        "CC",
        "sham",
        "full",
        "XBA",
        "XAB",
        "XCA",
        "LBA",
        "LAB",
        "TBA",
        "TAB",
    ]
    arms.extend(f"{arm}_t{n}" for arm in ("AA", "BB", "XBA", "XAB") for n in (3, 4))
    plan = [
        q
        for q in json.loads((ROOT / "plan.json").read_text())
        if q["op"] == "import" or q["name"] in {"Q2_" + a for a in arms}
    ]
    wanted = {q["name"] for q in plan if q["op"] != "step"}
    bank = {
        r["form"] + "_" + r["role"]: r
        for r in json.loads((ROOT / "inputs.json").read_text())
        if r["form"] + "_" + r["role"] in wanted
    }
    (root / "inputs.json").write_text(json.dumps(list(bank.values())))
    (root / "plan.json").write_text(json.dumps(plan))
    a, b = [bank["Q2_" + x]["target"][1] for x in "AB"]
    winners = {
        "AA": a,
        "BB": b,
        "CC": 77,
        "sham": a,
        "full": b,
        "XBA": b,
        "XAB": 1,
        "XCA": 56,
        "LBA": a,
        "LAB": b,
        "TBA": b,
        "TAB": a,
        "AA_t3": 106,
        "BB_t3": 43,
        "BB_t4": 64,
        "XBA_t3": 40,
        "XBA_t4": 58,
    }
    kv, tops, events = {}, {}, []
    for spec in plan:
        cmd = spec.copy()
        name = cmd["name"]
        if cmd["op"] == "import":
            # Compare a temporary copy of the archived evidence with the v2 inputs.
            for suffix in (".kv", ".f32"):
                source = f"01_F{name[1:]}{suffix}"
                shutil.copyfile(ROOT.parent / "kv-continuation-v1" / "D" / source, old / source)
                shutil.copyfile(ROOT / "parents" / (name + suffix), out / (name + suffix))
            z = np.fromfile(out / (name + ".f32"), dtype="<f4")
        else:
            if cmd["op"] == "prefill":
                kv[name] = list(generated(bank[name]))
                z = peak(bank[name]["t"])
            else:
                base, s, p = cmd["base"], cmd["s"], cmd["p"]
                if cmd["token"] is None:
                    if base not in tops or tops[base] in (1, 106):
                        continue
                    cmd["token"] = tops[base]
                before = kv[base]
                if s:
                    before = list(
                        swapped(bank[base], before, kv[s], kv[p], cmd["cut"], cmd["split"])
                    )
                save_cache(out / (name + ".before.kv"), before)
                kv[name] = list(append(before, cmd["token"]))
                z = peak(winners[name[3:]], b if name == "Q2_XCA" else None)
            save_cache(out / (name + ".kv"), kv[name])
            z.tofile(out / (name + ".f32"))
        tops[name] = int(z.argmax())
        events.extend(
            ({"event": "start", "cmd": cmd}, {"event": "done", "name": name, "top": tops[name]})
        )
    (out / "trace.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory(dir="/tmp")
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name) / "v2"
        fixture(cls.root)

    def reject(self, changes, reason):
        originals = {self.root / name: (self.root / name).read_bytes() for name in changes}
        try:
            for name, transformation in changes.items():
                path = self.root / name
                changed = transformation(originals[path])
                self.assertTrue(changed != originals[path], name)
                path.write_bytes(changed)
            with self.assertRaisesRegex(ValueError, reason):
                audit.audit(self.root)
        finally:
            for path, data in originals.items():
                path.write_bytes(data)

    def test_schedule(self):
        result = audit.audit(self.root)
        self.assertEqual(
            [result[k] for k in ("imports", "prefills", "decodes", "calls", "positions")],
            [6, 3, 17, 20, 44],
        )
        self.assertEqual(result["skipped"], ["Q2_AA_t4", "Q2_XAB_t3", "Q2_XAB_t4"])
        self.assertEqual(len(result["scores"]), 26)
        tied = result["scores"]["Q2_XCA"]
        self.assertEqual((tied["top"], tied["lead"], tied["targets"]["B"]["rank"]), (56, 0, 1))
        factors = result["factors"]
        self.assertEqual(len(factors), 7)
        for arm in ("BA", "AB"):
            x, t, l = [factors["Q2_" + channel + arm] for channel in "XTL"]
            for block, length, terminal in (("S", 2, 6), ("P", 5, 1)):
                self.assertEqual(x[block]["K5"]["changed"], length * 1024)
                self.assertEqual(t[block]["V0"]["changed"], terminal * 512)
                self.assertEqual(len(l[block]), 24)
            self.assertEqual(l["S"]["K11"]["changed"], 7 * 1024)
            self.assertEqual(l["P"]["V12"]["changed"], 7 * 512)

    def test_exchange_faults(self):
        # Replace pre and post together so provenance, not append integrity, must reject.
        for wrong, donor in (("XBA", "XAB"), ("LBA", "LAB"), ("TBA", "XBA")):
            with self.subTest(wrong=wrong):
                changes = {
                    f"run/Q2_{wrong}{suffix}": (
                        lambda _, p=self.root / f"run/Q2_{donor}{suffix}": p.read_bytes()
                    )
                    for suffix in (".kv", ".before.kv")
                }
                self.reject(changes, "copy")

    def test_signed_zero_is_not_an_active_factor(self):
        bank = {r: {"form": "test", "i": 1, "j": 2, "ids": [2, ord(r), 42]} for r in "AB"}
        key = (0, "K")
        command = {"name": "AB", "base": "A", "s": "A", "p": "B", "cut": None, "split": None}
        kv = {
            "A": {key: np.array([[1.0], [3.0], [0.0]], dtype="<f4")},
            "B": {key: np.array([[1.0], [4.0], [-0.0]], dtype="<f4")},
        }
        actual = np.array([[1.0], [3.0], [-0.0]], dtype="<f4")
        with self.assertRaisesRegex(ValueError, "inactive factor AB P"):
            audit.check_exchange(command, bank, kv, {key: actual})
        actual[2, 0] = 0.0
        with self.assertRaisesRegex(ValueError, "byte mismatch P copy"):
            audit.check_exchange(command, bank, kv, {key: actual})

    def test_corruption(self):
        for filename, patch, message in (
            ("D1_C.f32", lambda b: b[:-1], "changed import"),
            ("D2_A.kv", lambda b: b[:-4], "changed import"),
            ("Q2_A.kv", lambda b: b"bad!" + b[4:], "malformed"),
            ("Q2_B.kv", lambda b: b[:8] + struct.pack("<f", np.inf) + b[12:], "nonfinite"),
            ("Q2_C.f32", lambda b: struct.pack("<f", np.nan) + b[4:], "invalid logits"),
            ("Q2_BB.f32", lambda b: b[:-4], "logit size"),
            ("Q2_full.f32", lambda b: struct.pack("<f", -4.0) + b[4:], "replay logits"),
            ("Q2_sham.kv", lambda b: b[:-4] + struct.pack("<f", 0.0), "replay"),
            ("Q2_BB_t3.kv", lambda b: b[:8] + struct.pack("<f", -1.0) + b[12:], "append"),
            ("trace.jsonl", lambda b: b + b, "extra trace events"),
            ("trace.jsonl", lambda b: b"".join(b.splitlines(keepends=True)[:-1]), "missing events"),
        ):
            with self.subTest(filename=filename, message=message):
                self.reject({"run/" + filename: patch}, message)

    def test_plan_and_trace_faults(self):
        def append_steps(raw):
            plan = json.loads(raw)
            return json.dumps(
                plan + [{"op": "step", "name": f"excess{i}"} for i in range(241)]
            ).encode()

        self.reject({"plan.json": append_steps}, "step ceiling")
        for name, field, value, reason in (
            ("Q2_AA", "pos", 8, "position"),
            ("Q2_BB", "token", 0, "wrong first token"),
            ("Q2_LBA", "split", 24, "invalid layer split"),
            ("Q2_TBA", "cut", 9, "invalid position cut"),
        ):

            def fault(raw, name=name, field=field, value=value):
                plan = json.loads(raw)
                next(c for c in plan if c["name"] == name)[field] = value
                return json.dumps(plan).encode()

            def trace_fault(raw, name=name, field=field, value=value):
                events = [json.loads(line) for line in raw.splitlines()]
                next(e["cmd"] for e in events if e.get("cmd", {}).get("name") == name)[field] = (
                    value
                )
                return "".join(json.dumps(e) + "\n" for e in events).encode()

            with self.subTest(name=name):
                self.reject({"plan.json": fault, "run/trace.jsonl": trace_fault}, reason)


if __name__ == "__main__":
    unittest.main()
