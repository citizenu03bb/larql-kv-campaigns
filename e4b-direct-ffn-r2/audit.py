"""Independent, read-only replay of KV-Continuation v2 mechanics from raw files.

The caller verifies the frozen plan and input digests, controls parent access,
and determines scientific verdicts. This module loads no model or tokenizer.
"""

import json
import struct
from pathlib import Path

import numpy as np

VOCAB = 262144
EOS = (1, 106)
IMPORTS = {f"{g}{f}_{r}" for g in "DQRS" for f in (1, 2) for r in "ABC"} | {"D1_U","Q1_U"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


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
        targets[role] = {
            "id": token,
            "logit": value,
            "rank": 1 + int(np.count_nonzero(z > value)),
            "gap": value - (other if token == best else peak),
        }
    return {"top": best, "logit": peak, "lead": peak - other, "targets": targets}


def decode(text):
    return json.loads(text, object_pairs_hook=unique)


def inputs(root):
    rows = decode((root / "inputs.json").read_text())
    bank = {f"{r['form']}_{r['role']}": r for r in rows}
    require(len(bank) == len(rows) <= 32, "duplicate inputs or parent cap")
    for name, row in bank.items():
        ids = row["ids"]
        require(
            ids and ids[0] == 2 and ids.count(2) == 1 and len(ids) + 3 <= 512, f"positions {name}"
        )
        require(all(type(x) is int and 0 <= x < VOCAB for x in ids), f"token {name}")
        t = row["t"]
        for role in "AB":
            target = bank[f"{row['form']}_{role}"]["target"]
            require(
                len(target) >= 2 and target[0] == t and all(0 <= x < VOCAB for x in target),
                f"target {name} {role}",
            )
    return bank


def check_parents(bank, names):
    first, *others = (bank[name] for name in names)
    i, j, ids = first["i"], first["j"], first["ids"]
    require(0 < i < j < len(ids), "invalid boundaries " + str(names))
    for row in others:
        require(
            row["form"] == first["form"]
            and (i, j) == (row["i"], row["j"])
            and ids[:i] == row["ids"][:i]
            and ids[j:] == row["ids"][j:],
            "unaligned parents " + str(names),
        )
    return i, j, len(ids)


def check_exchange(cmd, bank, kv, before):
    """Prove byte provenance separately from numeric viability of each factor."""
    name = cmd["name"]
    base, s, p = cmd["base"], cmd["s"], cmd["p"]
    i, j, n = check_parents(bank, (base, s, p))
    cut = j if cmd["cut"] is None else cmd["cut"]
    split = cmd["split"]
    if split is None:
        require(type(cut) is int and i < cut < n, "invalid position cut " + name)
    else:
        require(cut == n and type(split) is int and 0 < split < 24, "invalid layer split " + name)
    stats = {"S": {}, "P": {}}
    for key, actual in before.items():
        layer, kind = key
        label = f"{name} {kind}{layer}"
        x, y = kv[s][key], kv[p][key]
        prefix = kv[base][key][:i]
        identical(x[:i], prefix, "S prefix " + label)
        identical(y[:i], prefix, "P prefix " + label)
        identical(actual[:i], prefix, "intact prefix " + label)
        # A layer split assigns all post-prefix positions of this source
        # to one donor. A position cut assigns two nonoverlapping slices.
        boundary = cut if split is None or layer < split else i
        for block, window, donor in (("S", slice(i, boundary), x), ("P", slice(boundary, n), y)):
            if window.start == window.stop:
                continue
            identical(actual[window], donor[window], block + " copy " + label)
            if s != p:
                delta = np.subtract(x[window], y[window], dtype=np.float64)
                stats[block][f"{kind}{layer}"] = {
                    "changed": int(np.count_nonzero(delta)),
                    "l2": float(np.sqrt((delta * delta).sum())),
                }
    if s != p:
        for block, matrices in stats.items():
            require(any(d["changed"] for d in matrices.values()), f"inactive factor {name} {block}")
    return stats


class Replay:
    def __init__(self, root):
        self.root = root
        self.path = root / "run"
        self.bank = inputs(root)
        self.expected = set()
        self.events = [decode(s) for s in self.file("trace.jsonl").read_text().splitlines()]
        self.kv = {}
        self.logits = {}
        self.scores = {}
        self.factors = {}
        self.forms = {}
        self.skipped = set()
        self.imports = set()
        self.parents = set()
        self.replays = {}
        self.positions = self.decodes = 0

    def file(self, filename):
        p = self.path / filename
        require(p.is_file() and not p.is_symlink(), "missing or linked " + filename)
        self.expected.add(filename)
        return p

    def step_input(self, cmd):
        """Resolve greedy IDs and EOS from earlier audited logits, never from the log."""
        name, base, form = cmd["name"], cmd["base"], cmd["form"]
        tail = name.endswith(("_t3", "_t4"))
        if tail:
            require(
                cmd["token"] is None and all(cmd[k] is None for k in ("s", "p", "cut", "split")),
                "invalid tail " + name,
            )
            stem = name[:-3]
            require(
                base == (stem if name.endswith("_t3") else stem + "_t3"),
                "invalid tail parent " + name,
            )
            if base in self.skipped or self.scores[base]["top"] in EOS:
                self.skipped.add(name)
                return None
            require(base not in self.parents, "tail needs a step " + name)
            cmd["token"] = self.scores[base]["top"]
        else:
            require(
                base in self.parents and cmd["token"] == self.bank[base]["t"],
                "wrong first token " + name,
            )
        require(
            self.forms[base] == form
            and type(cmd["pos"]) is int
            and cmd["pos"] == len(self.kv[base][0, "K"]) < 512,
            "position " + name,
        )
        if cmd["s"] is None:
            require(
                cmd["p"] is None and cmd["cut"] is None and cmd["split"] is None,
                "incomplete exchange " + name,
            )
        else:
            require({cmd["s"], cmd["p"]} <= self.parents, "missing donor " + name)
        return cmd["pos"]

    def prompt_input(self, cmd):
        name, form, role = cmd["name"], cmd["form"], cmd["role"]
        require(name == f"{form}_{role}" and name in self.bank, "unknown input " + name)
        n = len(self.bank[name]["ids"])
        if cmd["op"] == "import":
            require(name in IMPORTS, "unexpected import " + name)
            old = self.root.parent / "kv-continuation-v2" / "run"
            for suffix in (".kv", ".f32"):
                source = old / (name + suffix)
                require(
                    source.read_bytes() == self.file(name + suffix).read_bytes(),
                    "changed import " + str(source),
                )
            self.imports.add(name)
        else:
            require(cmd["op"] == "prefill" and name not in IMPORTS, "unexpected prefill " + name)
            self.positions += n
        self.parents.add(name)
        return n

    def record(self, cmd, n):
        name, form = cmd["name"], cmd["form"]
        index = 2 * len(self.scores)
        require(index + 1 < len(self.events), "missing events " + name)
        start, done = self.events[index : index + 2]
        require(
            start["event"] == "start"
            and json.dumps(start["cmd"], sort_keys=True) == json.dumps(cmd, sort_keys=True),
            "command mismatch " + name,
        )
        require(done["event"] == "done" and done["name"] == name, "missing completion " + name)
        self.forms[name] = form
        self.kv[name] = cache(self.file(name + ".kv"), n)
        raw = self.file(name + ".f32").read_bytes()
        require(len(raw) == VOCAB * 4, "logit size " + name)
        z = np.frombuffer(raw, dtype="<f4")
        require(np.isfinite(z).all() and np.abs(z).max() <= 30, "invalid logits " + name)
        ids = {role: self.bank[f"{form}_{role}"]["target"][1] for role in "AB"}
        ids["t1"] = self.bank[f"{form}_A"]["t"]
        score = summary(z, ids)
        require(type(done["top"]) is int and done["top"] == score["top"], "argmax " + name)
        self.logits[name], self.scores[name] = z, score

    def check_step(self, cmd):
        name, base, s, p = cmd["name"], cmd["base"], cmd["s"], cmd["p"]
        before = cache(self.file(name + ".before.kv"), cmd["pos"])
        for key, matrix in before.items():
            if s is None:
                identical(matrix, self.kv[base][key], f"clone {name} {key}")
            identical(matrix, self.kv[name][key][:-1], f"append {name} {key}")
        if s is not None:
            stats = check_exchange(cmd, self.bank, self.kv, before)
            if s == p:
                self.replays[name] = s
            else:
                self.factors[name] = stats

    def run(self):
        plan = decode((self.root / "plan.json").read_text())
        require(
            isinstance(plan, list) and len({c["name"] for c in plan}) == len(plan),
            "duplicate plan names",
        )
        require(sum(c["op"] == "step" for c in plan) <= 240, "step ceiling")
        for cmd in plan:
            name = cmd["name"]
            require(name and Path(name).name == name, "invalid name")
            if cmd["op"] == "step":
                n = self.step_input(cmd)
                if n is None:
                    continue
                self.decodes += 1
                self.positions += 1
                self.record(cmd, n + 1)
                self.check_step(cmd)
            else:
                self.record(cmd, self.prompt_input(cmd))
        require(self.imports == IMPORTS and self.parents == set(self.bank), "parent set")
        require(len(self.events) == 2 * len(self.scores), "extra trace events")
        observed = {p.name for p in self.path.iterdir() if p.suffix in (".kv", ".f32")}
        require(
            observed == self.expected - {"trace.jsonl"},
            "unexpected evidence " + str(observed - self.expected),
        )
        by_name = {c["name"]: c for c in plan}
        for name, source in self.replays.items():
            ref = source + self.bank[source]["role"]
            require(
                by_name[ref]["base"] == source and by_name[ref]["s"] is None,
                "invalid replay reference " + ref,
            )
            identical(self.logits[name], self.logits[ref], name + " replay logits")
            for key, x in self.kv[name].items():
                identical(x, self.kv[ref][key], f"replay {name} {key}")
        prefills = len(self.parents - self.imports)
        return {
            "calls": prefills + self.decodes,
            "imports": len(self.imports),
            "prefills": prefills,
            "decodes": self.decodes,
            "positions": self.positions,
            "scores": self.scores,
            "factors": self.factors,
            "skipped": sorted(self.skipped),
        }


def audit(root=Path(".")):
    try:
        return Replay(Path(root).resolve()).run()
    except (OSError, KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"invalid evidence: {exc}") from exc


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, allow_nan=False))
