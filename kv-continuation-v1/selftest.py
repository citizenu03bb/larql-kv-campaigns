"""Synthetic end-to-end checks for the controller and the offline verifier.

No worker, model, tokenizer or live evidence directory is used.  Values are
dyadic except where the test explicitly crosses the first-token threshold.
"""

import contextlib
import json
from pathlib import Path
import shutil
import struct
import tempfile
import unittest

import numpy as np

from controller import run
from verify import verify


ROOT = Path(__file__).resolve().parent
FORMS = ("F1", "F2")
WIDTHS = (512, 512, 512, 512, 512, 1024) * 4
TAIL_ARMS = ("AA", "BB", "BA", "AB")


def schedule(case):
    """Independent expected execution order, including variable tail lengths."""
    names = []
    for group, arms in (
        ("01", "A B C"),
        ("02", "AA BB CC"),
        ("03", "U N"),
        ("04", "UU N"),
        ("05", "AA BB"),
        ("06", "BB AA"),
        ("07", "BA AB"),
        ("08", "CA AC CB BC"),
        ("09", "UA AU UB BU"),
    ):
        for form in FORMS[:1] if group in ("03", "04", "09") else FORMS:
            for arm in arms.split():
                names.append(f"{group}_{'N' if arm == 'N' else form}_{arm}")
    for form in FORMS:
        for arm in TAIL_ARMS:
            if case == "eos2" and arm == "BA":
                continue
            names.append(f"10_{form}_{arm}_1")
            if case != "P":
                names.append(f"10_{form}_{arm}_2")
    return names


def cache_bytes(rows):
    # Each tag marks the source of a row. Include position, K/V and layer
    # separately so column/block/position errors cannot cancel one another.
    parts = []
    for layer, width in enumerate(WIDTHS):
        for kv in (0, 1):
            parts.append(struct.pack("<II", layer, width))
            matrix = np.empty((len(rows), width), dtype="<f4")
            for index, tag in enumerate(rows):
                matrix[index] = tag if tag == 0 else tag + 32 * index + 1024 * (2 * layer + kv)
            parts.append(matrix.tobytes())
    return b"".join(parts)


class Fixture:
    def __init__(self, phase, case):
        self.out = Path(phase)
        self.out.mkdir()
        self.case = case
        self.rows = {
            (x["form"], x["role"]): x
            for x in json.loads(Path("inputs.json").read_text())
            if x["phase"] == phase
        }
        self.second = {role: self.rows["F1", role]["target"][1] for role in "ABC"}
        self.plan = schedule(case)
        self.seen = []
        self.saved = {}

    def scores(self, group, form, arm, name):
        case = self.case
        a, b, c = self.second.values()
        z = np.full(262144, -8.0, dtype="<f4")
        if group in ("01", "03"):
            target = self.rows[form, arm]["target"]
            z[target[0] if target else 42] = 1
            z[43] = 0.9375 if case == "t1" and name == "01_F1_A" else 0
            if case == "u" and arm == "U":
                z[43] = 1  # correct ID tied with another ID
        elif group == "10":
            z[(106 if form == "F1" else 1) if case == "P" else 77] = 1
        elif arm in ("AA", "BB"):
            z[a] = z[b] = 0
            z[self.second[arm[0]]] = 0.875 if case == "t2" else 1.0
            z[43] = z.max() - 0.25  # native lead exactly .25, D0 exactly 2
        elif arm in ("BA", "AB"):
            direction = int(case == "P" or (case == "mixed" and form == "F2"))
            winner = self.second[arm[direction]]
            # S in F1 gives (u,v,w)=(.75,0,.25), F2=(1,.25,-.25).
            z[a] = z[b] = 0
            z[winner] = 0.5 if (form == "F1") == (winner == b) else 1.0
            z[43] = z[winner] - 0.25
            if case == "eos2" and arm == "BA":
                z[1] = 2.0
        else:
            z[c] = 1.0
            if case == "control" and name == "09_F1_BU":
                z[a] = z[43] = 2.0  # forbidden tie even though ID 43 wins
        return z

    def __call__(self, cmd):
        name = cmd["name"]
        if name != self.plan[len(self.seen)]:
            raise AssertionError((name, self.plan[len(self.seen)]))
        self.seen.append(name)
        group, form, arm, *tail = name.split("_")
        row = self.rows[form, arm[0]]
        i, j, n = row["i"], row["j"], len(row["ids"])
        if group in ("01", "03"):
            expected = dict(op="prefill", name=name, form=form, role=arm)
            tag = 2 + "ABCUN".index(arm)
            p = tag
            if self.case == "factor" and form == "F1" and arm in "AB":
                p = 0.0 if arm == "A" else -0.0
            rows = [1] * i + [tag] * (j - i) + [p] * (n - j)
        else:
            s = p = None
            if group == "10":
                base = (
                    f"{'02' if arm in ('AA', 'BB') else '07'}_{form}_{arm}"
                    if tail == ["1"]
                    else name[:-1] + "1"
                )
                rows, token = self.saved[base]
            else:
                token = row["t"]
                receiver = arm[0]
                if group == "06":
                    receiver = "A" if arm == "BB" else "B"
                elif group == "07":
                    receiver = "A"
                elif group in ("08", "09"):
                    receiver = next(x for x in arm if x in "AB")
                base = f"{'03' if group == '04' else '01'}_{form}_{receiver}"
                rows = self.saved[base][0]
                if group >= "05":
                    s, p = [f"{'03' if x == 'U' else '01'}_{form}_{x}" for x in arm]
                    rows = rows[:i] + self.saved[s][0][i:j] + self.saved[p][0][j:]
            expected = dict(
                op="step", name=name, form=form, token=token, pos=len(rows), base=base, s=s, p=p
            )
            (self.out / (name + ".before.kv")).write_bytes(cache_bytes(rows))
            rows = rows + [token]
        if expected != cmd:
            raise AssertionError((expected, cmd))
        z = self.scores(group, form, arm, name)
        self.saved[name] = (rows, int(z.argmax()))
        z.tofile(self.out / (name + ".f32"))
        (self.out / (name + ".kv")).write_bytes(cache_bytes(rows))


class EndToEnd(unittest.TestCase):
    def check_phase(self, phase, case, verdict, count):
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp, contextlib.chdir(tmp):
            for filename in ("inputs.json", "budget.tsv", "stimuli.tsv"):
                shutil.copyfile(ROOT / filename, filename)
            fixture = Fixture(phase, case)
            result = run(phase, fixture)
            self.assertEqual(fixture.seen, fixture.plan[:count])
            self.assertEqual(len(fixture.seen), count)
            audit = verify(phase)
            prefills = [k for k in fixture.seen if k[:2] in ("01", "03")]
            positions = sum(len(fixture.saved[k][0]) for k in prefills) + count - len(prefills)
            self.assertEqual(audit["positions"], positions)
            counts = {
                f"{i:02}": sum(k.startswith(f"{i:02}_") for k in fixture.seen) for i in range(1, 11)
            }
            self.assertEqual(audit["counts"], counts)
            self.assertEqual(result["spent"], counts)
            for report in (result, audit):
                self.assertEqual(report["verdict"], verdict)
                self.assertEqual(report["calls"], count)
                self.assertEqual(report["prefills"], len(prefills))
                self.assertEqual(report["decodes"], count - len(prefills))
            if case == "S":
                for form, expected in (("F1", (0.75, 0.0, 0.25)), ("F2", (1.0, 0.25, -0.25))):
                    self.assertEqual(tuple(result["forms"][form][k] for k in "uvw"), expected)
                self.corruptions(fixture.out)

    def corruptions(self, root):
        """Mutate a complete known-good phase, one fault at a time."""

        def reject(label, filename, patch):
            with self.subTest(fault=label):
                path = root / filename
                original = path.read_bytes()
                changed = patch(original)
                self.assertNotEqual(changed, original)
                try:
                    path.write_bytes(changed)
                    with self.assertRaises(ValueError):
                        verify(root.name)
                finally:
                    path.write_bytes(original)

        reject(
            "swapped A/B",
            "06_F1_BB.before.kv",
            lambda _: (root / "06_F1_AA.before.kv").read_bytes(),
        )
        reject(
            "swapped S/P",
            "07_F1_BA.before.kv",
            lambda _: (root / "07_F1_AB.before.kv").read_bytes(),
        )
        reject(
            "bad replay on losing logit", "05_F1_AA.f32", lambda b: struct.pack("<f", -7.0) + b[4:]
        )
        reject("bad copied final V row", "06_F1_AA.kv", lambda b: b[:-4] + struct.pack("<f", 0.0))
        reject(
            "one-position shift",
            "07_F2_BA.before.kv",
            lambda b: b[:8] + b[8 + 2048 : 8 + 4096] + b[8 + 2048 :],
        )
        reject("NaN in logits", "01_F1_B.f32", lambda b: struct.pack("<f", np.nan) + b[4:])
        reject("infinite KV", "01_F1_A.kv", lambda b: b[:8] + struct.pack("<f", np.inf) + b[12:])
        reject("overrun", "trace.jsonl", lambda b: b + b"".join(b.splitlines(keepends=True)[-2:]))
        reject(
            "missing completion",
            "trace.jsonl",
            lambda b: b"".join(b.splitlines(keepends=True)[:-1]),
        )

    def test_scientific_gates(self):
        for args in (
            ("D", "S", "DOMINANCE_S", 56),
            ("Q", "P", "DOMINANCE_P", 48),
            ("D", "control", "NON_SPECIFIQUE", 56),
            ("D", "mixed", "SANS_DOMINANCE_STABLE", 56),
            ("Q", "eos2", "SANS_DOMINANCE_STABLE", 52),
            ("D", "t1", "STOP_T1", 6),
            ("Q", "t2", "STOP_T2", 12),
            ("D", "u", "STOP_U", 14),
            ("D", "factor", "STOP_FACTEUR", 16),
        ):
            with self.subTest(case=args):
                self.check_phase(*args)


if __name__ == "__main__":
    unittest.main()
