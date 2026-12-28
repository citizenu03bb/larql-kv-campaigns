"""Rebuild both hybrid pre-decode caches, then undo the swap. No model or network.

The displayed choices are archived, not regenerated. Python standard library only.
"""

import argparse
import csv
import hashlib
import io
import json
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def swap(a, b, n, begin, end, family):
    """Exchange aligned K and V in two serialized caches in the v2/v3 worker layout."""
    check(0 < begin < end < n and family in {"I", "X"}, "bornes ou coupe incorrectes")
    left, right = bytearray(a), bytearray(b)
    off = size = 0
    for layer in range(24):
        width = 1024 if layer % 6 == 5 else 512
        header = struct.pack("<II", layer, width)
        for _ in ("K", "V"):
            check(
                a[off : off + 8] == b[off : off + 8] == header,
                f"matrice invalide en L{layer}",
            )
            off += 8
            i, j = off + 4 * width * begin, off + 4 * width * end
            check(a[off:i] == b[off:i], f"préfixes différents en L{layer}")
            if family == "X" or layer >= 12:
                left[i:j], right[i:j] = b[i:j], a[i:j]
                size += j - i
            off += 4 * width * n
    check(off == len(a) == len(b), "longueur du cache incorrecte")
    return bytes(left), bytes(right), size


def demonstrate(form, family):
    prior = form[0] not in "GH" and family == "X"
    base = HERE.parent / "kv-continuation-v2" if prior else HERE
    hashes = {}
    for manifest in ("results.sha256", "freeze.sha256", "run.sha256"):
        content = (base / manifest).read_bytes()
        if manifest in hashes:
            check(hashlib.sha256(content).hexdigest() == hashes[manifest], manifest)
        for line in content.decode().splitlines():
            digest, path = line.split("  ", 1)
            hashes[path] = digest

    def read(rel):
        raw = (base / rel).read_bytes()
        check(
            hashlib.sha256(raw).hexdigest() == hashes[rel],
            f"empreinte différente pour {rel}",
        )
        return raw

    def table(name, field):
        rows = csv.DictReader(io.StringIO(read(name + ".tsv").decode()), delimiter="\t")
        return {
            r[field]: r
            for r in rows
            if r["form"] == form and r.get("family", family) == family
        }

    bank = {r["role"]: r for r in json.loads(read("inputs.json")) if r["form"] == form}
    native, hybrid = table("baseline", "role"), table("matrix", "arm")
    decision = json.loads(read("decision.json"))["forms"][form][family]
    a = bank["A"]
    i, j, n = a["i"], a["j"], len(a["ids"])
    for row in bank.values():
        ids = row["ids"]
        check(
            (i, j, n) == (row["i"], row["j"], len(ids))
            and ids[:i] == a["ids"][:i]
            and ids[j:] == a["ids"][j:],
            "désalignement des prompts",
        )
    parents = {role: read(f"run/{form}_{role}.kv") for role in bank}
    checked = set()
    for pair in hybrid:
        if pair in checked:
            continue
        x, y = (parents[r] for r in pair)
        xy, yx, size = swap(x, y, n, i, j, family)
        check(
            xy == read(f"run/{form}_{family}{pair[::-1]}.before.kv"),
            "premier hybride différent",
        )
        check(
            yx == read(f"run/{form}_{family}{pair}.before.kv"),
            "second hybride différent",
        )
        check(swap(xy, yx, n, i, j, family) == (x, y, size), "échange non réversible")
        checked.update((pair, pair[::-1]))
    check(
        checked == set(hybrid) and len(checked) == (10 if "U" in bank else 6),
        "témoins incomplets",
    )
    mode = "premier token spontané" if form[0] in "GH" else "premier token fourni"
    print(
        f"{form} {family} · {mode} · {size // 1024} Kio par sens · {len(checked)} caches vérifiés et restaurés"
    )
    for role, arm in [("A", "BA"), ("B", "AB")]:
        orig = json.loads(native[role]["response"]).strip()
        hit = hybrid[arm]
        obs = (
            json.loads(hit["response"]).strip()
            if "response" in hit
            else native[role]["cue"].lstrip("▁") + " " + hit["top"].lstrip("▁")
        )
        print(
            f"  {bank[role]['prompt']} …  {orig} → {obs}  (avance {float(hit['lead']):.3f})"
        )
    print(
        "  Admissible",
        "oui" if decision["eligible"] else "non",
        "· transfert brut",
        "oui" if decision["raw"] == "first" else "non",
        "· veto",
        ",".join(decision["violations"]) or "aucun",
        "· strict",
        "oui" if decision["strict"] == "first" else "non",
    )
    return len(checked)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Reconstitue les caches avant décodage. Les réponses affichées proviennent des archives vérifiées."
    )
    available = ["D1", "D2", "Q1", "Q2", "R1", "R2", "S1", "S2", "G1", "H1"]
    parser.add_argument("forme", choices=[*available, "toutes"])
    parser.add_argument("coupe", choices=("I", "X", "deux"), default="I", nargs="?")
    args = parser.parse_args()
    forms = available if args.forme == "toutes" else [args.forme]
    cuts = "IX" if args.coupe == "deux" else args.coupe
    total = sum(demonstrate(f, g) for f in forms for g in cuts)
    if total > 10:
        print(total, "hybrides reconstruits à l’octet près, sans inférence.")
