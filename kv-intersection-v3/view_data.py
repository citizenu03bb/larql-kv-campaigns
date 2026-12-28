"""Combine the two verified archives into one compact set of A/B/C grids."""

import json
from pathlib import Path

from tokenizers import Tokenizer

t = Tokenizer.from_file(
    "/mnt/models/larql-vindexes/gemma-4-e4b-upstream-20260811-q4k.vindex/tokenizer.json"
)
old = Path("../kv-continuation-v2")


def load(path):
    return json.loads(path.read_text())


def token(idx):
    return t.id_to_token(idx).replace("▁", " ").strip() or "␣"


def name(row):
    return t.decode(row["ids"][row["i"] : row["j"]]).strip()


def verdict(row):
    text = "Aucun transfert bidirectionnel qualifié"
    if not row["eligible"]:
        text = "Références insuffisantes"
    if row["raw"]:
        text = "La réponse suit les " + (
            "lignes" if row["raw"] == "first" else "colonnes"
        )
    if row["violations"]:
        text += " · Veto des témoins " + ", ".join(row["violations"])
    if row["strict"]:
        text += " · Dominance stricte"
    elif row["specific"]:
        text += " · Témoins passés sans dominance stricte"
    return text


def collect(f, blocks, bank, scores):
    fresh = f[0] in "GH"
    parents = {r: bank[f + "_" + r] for r in "ABC"}
    names = {r: name(v) for r, v in parents.items()}
    cue = parents["A"]["t"]
    answers = {
        row["target"][1]: idx
        for idx, row in enumerate(parents.values(), 1)
        if len(row["target"]) > 1
    }
    item = {
        "names": names,
        "cue": token(cue),
        "prompt": parents["A"]["prompt"].replace(names["A"], "[sujet]"),
        "fresh": fresh,
    }
    for fam in "IXLT":
        if fam not in blocks:
            continue
        row = blocks[fam]
        cells = {}
        for i in "ABC":
            for j in "ABC":
                key = i + j
                z = scores[f + "_" + ("" if i == j else fam) + key]
                receiver = j if j in "AB" else i
                first = scores[f + "_" + receiver]["top"] if fresh else cue
                m = z["targets"]["B"]["logit"] - z["targets"]["A"]["logit"]
                cells[key] = [
                    token(z["top"]),
                    round(z["lead"], 4),
                    round(m, 4),
                    answers.get(z["top"], 0) if first == cue else 0,
                    key in row["violations"],
                    t.decode([first, z["top"]], skip_special_tokens=False).strip(),
                ]
        item[fam] = {"cells": cells, "note": verdict(row)}
    return item


if __name__ == "__main__":
    bank = {r["form"] + "_" + r["role"]: r for r in load(Path("inputs.json"))}
    prev = load(old / "verified.json")["scores"]
    new = load(Path("verified.json"))["scores"]
    assert all(
        prev[k] == new[k]
        for k in set(prev) & set(new)
        if not k.endswith(("_sham", "_full"))
    )
    both = {**prev, **new}
    older = load(old / "decision.json")["forms"]
    obj = {
        f: collect(f, {**older.get(f, {}), **blocks}, bank, both)
        for f, blocks in load(Path("decision.json"))["forms"].items()
    }
    assert (
        len(obj) == 10
        and sum(
            len(r["cells"])
            for cols in obj.values()
            for k, r in cols.items()
            if k in {"I", "X", "L", "T"}
        )
        == 288
    )
    print(
        json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace(
            "<", "\\u003c"
        )
    )
