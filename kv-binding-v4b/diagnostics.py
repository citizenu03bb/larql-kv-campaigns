"""Exploratory readout for a symbol change and for collateral effects. No inference."""

from audit import np, root, ids, string, json, re, Path, score

jobs = {
    j["name"]: j
    for j in map(json.loads, (root / "jobs.jsonl").read_text().splitlines())
}


def step(key, n):
    j = jobs[key]
    return np.fromfile(root / f"{key}_{len(j['ids']) - 1 + n}.f32", "<f4").astype(float)


def js(x, y):
    a = x - np.logaddexp.reduce(x)
    b = y - np.logaddexp.reduce(y)
    m = np.logaddexp(a, b) - np.log(2)
    return 0.5 * (np.exp(a) @ (a - m) + np.exp(b) @ (b - m))


def mass(j):
    # Accept a period followed by whitespace as sentence punctuation.
    text = string(j["seq"])
    m = re.match(r" (\d{3}(?:\.\d+)?)(?=\s|\.\s|$)", text)
    return float(m[1]) if m else None


def review():
    tab = [
        "job\tcommon_steps\tlogits_delta_vs_reference\tfraction_of_text_effect\tjs_vs_reference\tjs_vs_text"
    ]
    masses = ["job\tdecoded\treadable_mass\tmin_lead_first4\tstrict_receiver"]
    for key, j in jobs.items():
        if not j["free"]:
            continue
        m, q, r = key
        r = int(r)
        if q == "M":
            masses.append(
                "\t".join(
                    map(
                        str,
                        [
                            key,
                            json.dumps(string(j["seq"])),
                            mass(j),
                            min(j["leads"][:4]),
                            score(j, q, r),
                        ],
                    )
                )
            )
        if m not in "XIVJ":
            continue
        ref = ("B" if m == "J" else "C") + key[1:]
        text = "X" + key[1:]
        n = {"P": 0, "T": 0, "N": 1, "M": 2, "U": 0}[q]
        if any(jobs[k]["seq"][:n] != jobs[ref]["seq"][:n] for k in (key, text)):
            continue
        a, b, c = [step(k, n) for k in (ref, text, key)]
        targets = {
            "P": [" Au", " Ag"],
            "T": [" Au", " Ag"],
            "U": [" Au", " Ag"],
            "N": ["7", "4"],
            "M": ["9", "0"],
        }[q]
        x, y = [ids(v)[0] for v in targets]
        if r:
            x, y = y, x

        def contrast(z):
            return z[y] - z[x]

        obs = contrast(c) - contrast(a)
        full = contrast(b) - contrast(a)
        frac = (
            round(obs / full, 5) if q in "PT" and m != "J" and abs(full) > 0.01 else "-"
        )
        tab.append(
            "\t".join(
                map(
                    str,
                    [
                        key,
                        n,
                        round(obs, 5),
                        frac,
                        round(js(a, c), 7),
                        round(js(b, c), 7) if m != "J" else "-",
                    ],
                )
            )
        )
    Path("diagnostics.tsv").write_text("\n".join(tab) + "\n")
    Path("masses.tsv").write_text("\n".join(masses) + "\n")


if __name__ == "__main__":
    review()
