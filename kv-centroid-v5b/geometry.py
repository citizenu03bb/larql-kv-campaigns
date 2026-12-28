"""Descriptive analysis in value space, after the freeze. No neural computation."""

from audit import rows, Path, np, json, root

cases = json.load(open("plan.json"))


def values(file):
    return np.frombuffer(
        b"".join(
            v
            for (l, k, i), v in rows(file, 5).items()
            if l >= 12 and k == "V" and i == 4
        ),
        "<f4",
    ).astype(float)


def v4(i):
    return values(Path(f"../kv-selectivity-v4/run/donor{i}_0.kv"))


def measure():
    extra = [values(root / f"extra{i}_0.kv") for i in range(12)]
    names = (
        ["Manchester", "Edinburgh"]
        + cases["extra"][:6]
        + ["Boston", "Seattle"]
        + cases["extra"][6:]
    )
    x = np.stack([v4(0), v4(1), *extra[:6], v4(2), v4(3), *extra[6:]])
    u = x[:8].mean(0)
    v = x[8:].mean(0)
    diff = v - u
    within = np.concatenate([x[:8] - u, x[8:] - v])
    _, s, b = np.linalg.svd(within, full_matrices=False)
    basis = b[s > s.max() * 1e-10]
    assert len(basis) == 14
    lines = ["method\tnorm\twithin_fraction_energy\tcosine_centroid"]
    forms = {}
    for m in "VEAZ":
        a = np.fromfile(root / f"{m}.direction", "<f4").astype(float)
        forms[m] = a
        lines.append(
            "\t".join(
                map(
                    str,
                    [
                        m,
                        np.linalg.norm(a),
                        np.linalg.norm(basis @ a) ** 2 / (a @ a),
                        a @ diff / np.linalg.norm(diff) / np.linalg.norm(a),
                    ],
                )
            )
        )
    Path("geometry.tsv").write_text("\n".join(lines) + "\n")
    lines = [
        "city\tmethod\taxis_coordinate\tnearest_reference\tnearest_distance\tdistance_to_native"
    ]
    for path, cities in [
        (Path("../kv-direction-v5/run"), ["Glasgow", "Philadelphia"]),
        (root, cases["cities"]),
    ]:
        for i, name in enumerate(cities):
            a = values(path / f"city{i}_0.kv")
            for m in "BV" if path != root else "BVEA":
                y = a if m == "B" else a + (1 - 2 * i) * forms[m]
                d = np.linalg.norm(x - y, axis=1)
                coord = (y - u) @ diff / (diff @ diff)
                lines.append(
                    "\t".join(
                        map(
                            str,
                            [
                                name,
                                m,
                                coord,
                                names[int(d.argmin())],
                                d.min(),
                                np.linalg.norm(a - y),
                            ],
                        )
                    )
                )
    Path("neighbors.tsv").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    measure()
