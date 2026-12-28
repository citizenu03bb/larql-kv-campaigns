"""Verify one frozen KV-continuation phase from raw evidence, with no inference.

Run python -B verify.py D (or Q) from the campaign directory.  The caller
handles campaign-level authorization, provenance, resource and D/Q checks.
"""

import csv
import hashlib
import io
import json
from pathlib import Path
import struct
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
FORMS = ("F1", "F2")
VOCAB = 262144
EOS = (1, 106)
FROZEN = {
    "inputs.json": "200682b31b053277e857da571e4ebe52132fc63ab08c08fa013cd64586ceac14",
    "budget.tsv": "7d6daf7e3648d24e5bb6095749f3fdc0e3635b312c9cd8f727f3e52d87a388cf",
    "stimuli.tsv": "ec26aa6328e4d9cc94bb0f69043b73457901b7d712e9f696fbd748d7632a7cea",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def frozen(name):
    content = (ROOT / name).read_bytes()
    require(hashlib.sha256(content).hexdigest() == FROZEN[name], "changed " + name)
    return content.decode("utf8")


def table(name, phase):
    rows = csv.DictReader(io.StringIO(frozen(name)), delimiter="\t")
    return [r for r in rows if r["phase"] == phase]


def inputs(phase):
    bank = {
        (r["form"], r["role"]): r for r in json.loads(frozen("inputs.json")) if r["phase"] == phase
    }
    for spec in table("stimuli.tsv", phase):
        key = spec["form"], spec["role"]
        row = bank[key]
        tok, i, j = row["ids"], row["i"], row["j"]
        require(
            tok[0] == 2 and tok.count(2) == 1 and len(tok) + 3 <= 512, f"bad native positions {key}"
        )
        require(
            row["prompt"] == spec["prompt"] and row["t"] == int(spec["t1_step_id"]),
            f"changed prompt {key}",
        )
        if key == ("N", "N"):
            require(row["target"] == [] and i == j == 0, "neutral input")
            continue
        ref = bank[row["form"], "A"]
        require(row["target"] == list(map(int, spec["native_ids"].split())), f"answer {key}")
        require(
            0 < i < j < len(tok)
            and (i, j) == (ref["i"], ref["j"])
            and tok[:i] == ref["ids"][:i]
            and tok[j:] == ref["ids"][j:]
            and tok[i:j] == list(map(int, spec["subject_ids"].split())),
            f"boundaries {key}",
        )
    return bank


def unique(pairs):
    require(len(pairs) == len(dict(pairs)), "duplicate JSON key")
    return dict(pairs)


def cache(path, n):
    """Parse exactly two matrices per physical source. No aliases on disk."""
    data = path.read_bytes()
    offset = 0
    result = {}
    for layer in range(24):
        width = 1024 if layer in (5, 11, 17, 23) else 512
        for kind in "KV":
            end = offset + 8 + n * width * 4
            require(
                end <= len(data) and struct.unpack_from("<II", data, offset) == (layer, width),
                f"{path} malformed {kind}{layer} at {offset}",
            )
            x = np.frombuffer(data, dtype="<f4", count=n * width, offset=offset + 8)
            require(np.isfinite(x).all(), f"nonfinite {path} {kind}{layer}")
            result[layer, kind] = x.reshape(n, width)
            offset = end
    require(offset == len(data), f"extra bytes {path}")
    return result


def identical(x, y, label):
    # Compare bits, not floating-point equality: +0 and -0 differ on copies.
    require(np.array_equal(x.view("<u4"), y.view("<u4")), f"byte mismatch {label}")


def summary(z, ids):
    best = int(z.argmax())
    other = float(np.partition(z, -2)[-2])
    peak = float(z[best])
    targets = {}
    for role, token in ids.items():
        value = float(z[token])
        targets[role] = dict(
            id=token,
            logit=value,
            rank=1 + int(np.count_nonzero(z > value)),
            gap=value - (other if token == best else peak),
        )
    return dict(top=best, logit=peak, lead=peak - other, targets=targets)


def classify(m, ba, ab, a, b):
    d = m["BB"] - m["AA"]
    require(d >= 2.0, "ineligible contrast")
    u = (m["BA"] - m["AA"]) / d
    v = (m["AB"] - m["AA"]) / d
    interaction = m["BB"] - m["BA"] - m["AB"] + m["AA"]
    w = interaction / d
    decision = None
    if abs(w) <= 0.25 and min(ba["lead"], ab["lead"]) >= 0.25:
        winners = ba["top"], ab["top"]
        if winners == (b, a) and abs(u - 1) <= 0.25 and abs(v) <= 0.25:
            decision = "S"
        elif winners == (a, b) and abs(v - 1) <= 0.25 and abs(u) <= 0.25:
            decision = "P"
    return dict(m=m, D0=d, u=u, v=v, I=interaction, w=w, dominance=decision)


class Audit:
    def __init__(self, phase, directory):
        self.phase = phase
        self.path = Path(directory)
        self.bank = inputs(phase)
        self.t = self.bank["F1", "A"]["t"]
        self.second = {role: self.bank["F1", role]["target"][1] for role in "ABC"}
        self.budget = {r["order"]: int(r["total_max"]) for r in table("budget.tsv", phase)}
        self.counts = dict.fromkeys(self.budget, 0)
        self.events = [
            json.loads(line, object_pairs_hook=unique)
            for line in (self.path / "trace.jsonl").read_text().splitlines()
        ]
        require(len(self.events) <= 112 and len(self.events) % 2 == 0, "trace length")
        self.files = set()
        self.prefills = self.positions = 0
        self.kv, self.z, self.scores = {}, {}, {}
        self.factors, self.tails, self.controls, self.contrasts = {}, {}, {}, {}

    def file(self, name):
        p = self.path / name
        require(p.is_file() and not p.is_symlink(), "missing or linked " + name)
        self.files.add(name)
        return p

    def record(self, cmd, n):
        name = cmd["name"]
        index = 2 * len(self.scores)
        require(index + 1 < len(self.events), "missing call " + name)
        start, done = self.events[index : index + 2]
        require(
            start["event"] == "start"
            and json.dumps(start["cmd"], sort_keys=True) == json.dumps(cmd, sort_keys=True),
            f"wrong call #{index // 2 + 1}, expected {cmd}",
        )
        require(
            name not in self.scores and done["event"] == "done" and done["name"] == name,
            "completion " + name,
        )
        self.counts[name[:2]] += 1
        self.kv[name] = cache(self.file(name + ".kv"), n)
        raw = self.file(name + ".f32").read_bytes()
        require(len(raw) == VOCAB * 4, "logit size " + name)
        z = np.frombuffer(raw, dtype="<f4")
        require(np.isfinite(z).all() and np.abs(z).max() <= 30, "invalid logits " + name)
        ids = dict(self.second, t1=self.t, U=self.bank["F1", "U"]["target"][0])
        score = summary(z, ids)
        require(type(done["top"]) is int and done["top"] == score["top"], "argmax " + name)
        self.z[name], self.scores[name] = z, score
        return name

    def prefill(self, line, form, role):
        n = len(self.bank[form, role]["ids"])
        self.prefills += 1
        self.positions += n
        return self.record(
            dict(op="prefill", name=f"{line}_{form}_{role}", form=form, role=role), n
        )

    def step(self, name, base, s=None, p=None):
        form = name.split("_")[1]
        parent = self.kv[base]
        n = len(parent[0, "K"])
        token = self.scores[base]["top"] if name.startswith("10_") else self.t
        cmd = dict(op="step", name=name, form=form, token=token, pos=n, base=base, s=s, p=p)
        self.positions += 1
        self.record(cmd, n + 1)
        before = cache(self.file(name + ".before.kv"), n)
        for key, x in before.items():
            label = f"{name} {key}"
            if s is None:
                identical(x, parent[key], label)
            else:
                row = self.bank[form, "A"]
                i, j = row["i"], row["j"]
                expected = np.concatenate(
                    (parent[key][:i], self.kv[s][key][i:j], self.kv[p][key][j:])
                )
                identical(x, expected, label)
                if name.startswith("07_"):
                    identical(x[:i], self.kv[f"01_{form}_B"][key][:i], label + " reverse")
            identical(x, self.kv[name][key][:-1], label + " append")
        return name

    def check_factors(self):
        active = True
        for form in FORMS:
            row = self.bank[form, "A"]
            i, j = row["i"], row["j"]
            for pair in ["AB", "AC", "BC", "AU", "BU"] if form == "F1" else ["AB", "AC", "BC"]:
                left, right = (self.kv[f"{'03' if r == 'U' else '01'}_{form}_{r}"] for r in pair)
                result = {}
                for block, window in (("S", slice(i, j)), ("P", slice(j, None))):
                    details = {}
                    for (layer, kind), x in left.items():
                        y = right[layer, kind]
                        identical(x[:i], y[:i], f"prefix {form} {pair} {layer} {kind}")
                        delta = np.subtract(x[window], y[window], dtype=np.float64)
                        details[f"{kind}{layer}"] = dict(
                            changed=int(np.count_nonzero(delta)),
                            l2=float(np.sqrt((delta * delta).sum())),
                        )
                    result[block] = details
                    if not any(d["changed"] for d in details.values()):
                        active = False
                self.factors[form + "_" + pair] = result
        return active

    def exchange(self, line, form, arm, receiver):
        def parent(role):
            return f"{'03' if role == 'U' else '01'}_{form}_{role}"

        name = self.step(f"{line}_{form}_{arm}", parent(receiver), parent(arm[0]), parent(arm[1]))
        if line in ("05", "06"):
            reference = f"02_{form}_{arm}"
            identical(self.z[name], self.z[reference], name + " replay logits")
            for key, x in self.kv[name].items():
                identical(x, self.kv[reference][key], f"{name} replay {key}")
        if line in ("08", "09"):
            forbidden = "B" if receiver == "A" else "A"
            score = self.scores[name]
            top = score["top"]
            hit = score["targets"][forbidden]["rank"] == 1
            outcome = (
                "receiver"
                if top == self.second[receiver]
                else "c"
                if top == self.second["C"]
                else "other"
            )
            self.controls[name] = dict(forbidden=forbidden, violation=hit, outcome=outcome)

    def contrast(self, form):
        def gap(name):
            z = self.z[name]
            return float(z[self.second["B"]]) - float(z[self.second["A"]])

        native = {arm: gap(f"02_{form}_{arm}") for arm in ("AA", "BB")}
        if f"07_{form}_BA" not in self.z:
            return dict(m=native, D0=native["BB"] - native["AA"])
        hybrids = {arm: gap(f"07_{form}_{arm}") for arm in ("BA", "AB")}
        return classify(
            {**native, **hybrids},
            self.scores[f"07_{form}_BA"],
            self.scores[f"07_{form}_AB"],
            self.second["A"],
            self.second["B"],
        )

    def finish(self, verdict, through):
        calls = len(self.scores)
        require(len(self.events) == 2 * calls, "unplanned calls after " + verdict)
        observed = {p.name for p in self.path.iterdir() if p.suffix in (".kv", ".f32")}
        require(observed == self.files, f"unexpected evidence {observed ^ self.files}")
        for line, maximum in self.budget.items():
            expected = maximum if int(line) <= through else 0
            require(
                self.counts[line] <= expected if line == "10" else self.counts[line] == expected,
                "budget row " + line,
            )
        require(calls <= 56 and self.prefills <= 8 and calls - self.prefills <= 48, "phase ceiling")
        return dict(
            phase=self.phase,
            verdict=verdict,
            calls=calls,
            prefills=self.prefills,
            decodes=calls - self.prefills,
            positions=self.positions,
            counts=self.counts,
            scores=self.scores,
            factors=self.factors,
            contrasts=self.contrasts,
            controls=self.controls,
            tails=self.tails,
        )

    def run(self):
        first = [self.prefill("01", f, r) for f in FORMS for r in "ABC"]
        if any(self.scores[k]["targets"]["t1"]["gap"] < 0.10 for k in first):
            return self.finish("STOP_T1", 1)
        for form in FORMS:
            for role in "ABC":
                self.step(f"02_{form}_{role * 2}", f"01_{form}_{role}")
            self.contrasts[form] = self.contrast(form)
        if any(
            self.scores[f"02_{f}_{r * 2}"]["targets"][r]["gap"] < 0.25 for f in FORMS for r in "ABC"
        ) or any(c["D0"] < 2 for c in self.contrasts.values()):
            return self.finish("STOP_T2", 2)
        u = self.prefill("03", "F1", "U")
        neutral = self.prefill("03", "N", "N")
        if self.scores[u]["targets"]["U"]["gap"] <= 0:
            return self.finish("STOP_U", 3)
        self.step("04_F1_UU", u)
        self.step("04_N_N", neutral)
        if not self.check_factors():
            return self.finish("STOP_FACTEUR", 4)
        for line, arms, receivers in (
            ("05", ("AA", "BB"), "AB"),
            ("06", ("BB", "AA"), "AB"),
            ("07", ("BA", "AB"), "AA"),
            ("08", ("CA", "AC", "CB", "BC"), "AABB"),
            ("09", ("UA", "AU", "UB", "BU"), "AABB"),
        ):
            for form in ("F1",) if line == "09" else FORMS:
                for arm, receiver in zip(arms, receivers, strict=True):
                    self.exchange(line, form, arm, receiver)
        for form in FORMS:
            self.contrasts[form] = self.contrast(form)
            for arm in ("AA", "BB", "BA", "AB"):
                name = f"{'02' if arm[0] == arm[1] else '07'}_{form}_{arm}"
                ids = [self.t, self.scores[name]["top"]]
                for k in (1, 2):
                    if ids[-1] in EOS:
                        break
                    name = self.step(f"10_{form}_{arm}_{k}", name)
                    ids.append(self.scores[name]["top"])
                self.tails[f"{form}_{arm}"] = dict(ids=ids, repeated=len(set(ids)) < len(ids))
        decisions = {c["dominance"] for c in self.contrasts.values()}
        if any(c["violation"] for c in self.controls.values()):
            verdict = "NON_SPECIFIQUE"
        elif len(decisions) != 1 or None in decisions:
            verdict = "SANS_DOMINANCE_STABLE"
        else:
            verdict = "DOMINANCE_" + decisions.pop()
        return self.finish(verdict, 10)


def verify(phase, directory=None):
    require(phase in ("D", "Q"), "expected D or Q")
    try:
        return Audit(phase, phase if directory is None else directory).run()
    except (OSError, KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"invalid {phase} evidence: {exc}") from exc


if __name__ == "__main__":
    require(len(sys.argv) == 2, "usage: verify.py D|Q")
    print(json.dumps(verify(sys.argv[1]), sort_keys=True, allow_nan=False))
