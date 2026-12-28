"""Cross-check a completed phase and create its immutable evidence inventory."""

import hashlib
import json
import math
from pathlib import Path
import subprocess as sp
import sys
from verify import verify

if not __debug__:
    raise RuntimeError("assertions required")
phase = sys.argv[1]
assert phase in ("D", "Q")
p = Path(phase)


def read(name):
    return json.loads((p / name).read_text())


def crosscheck():
    start, receipt, post = map(read, ("permission", "receipt.json", "post.json"))
    assert receipt["rc"] == 0 and 0 < receipt["elapsed"] <= 2700
    assert (
        start["model_before"]
        <= start["ready"]["time"]
        < receipt["after"]["time"]
        <= post["model_after"]
    )
    assert post["files"] == 17 and not start["ready"]["heavy"]
    assert (p / "permission").stat().st_mtime >= Path("freeze.sha256").stat().st_mtime
    assert not any(c.startswith("kv_continuation") for _, c, _ in receipt["after"]["heavy"])
    stats = (p / "stats").read_text().splitlines()

    def vals(key):
        return [
            s.split("=")[1] for s in stats if s.startswith(key + "=") and s.split("=")[1].isdigit()
        ]

    for key, cap in [("MemoryHigh", 22), ("MemoryMax", 24), ("MemorySwapMax", 8)]:
        assert set(vals(key)) == {str(cap * 2**30)}, (key, vals(key))
    peaks = {key: max(map(int, vals(key))) for key in ("MemoryPeak", "MemorySwapPeak")}
    assert peaks["MemoryPeak"] <= 24 * 2**30 and peaks["MemorySwapPeak"] <= 8 * 2**30
    v = verify(phase)
    a = read("decision.json")
    for key in ("calls", "verdict", "prefills", "decodes"):
        assert a[key] == v[key], key
    assert a["spent"] == v["counts"] and a["tops"] == {k: s["top"] for k, s in v["scores"].items()}
    for f, detail in v["contrasts"].items():
        if "dominance" in detail:
            assert detail["dominance"] == a["forms"][f]["h"]
            for k in ("u", "v", "w"):
                assert math.isclose(detail[k], a["forms"][f][k], abs_tol=1e-12, rel_tol=1e-12)
    if phase == "Q":
        assert Path("D.sha256").stat().st_mtime < start["pre"]["time"]
        assert json.loads(Path("D/verified.json").read_text())["verdict"] in (
            "DOMINANCE_S",
            "DOMINANCE_P",
        )
    return v, peaks


sp.run(
    ["sha256sum", "-c", "--quiet", "draft-0.1.sha256", "design.sha256", "freeze.sha256"]
    + (["D.sha256"] if phase == "Q" else []),
    check=True,
)
v, peaks = crosscheck()
manifest = Path(phase + ".sha256")
if not manifest.exists():
    with (p / "verified.json").open("x") as out:
        json.dump(v, out, indent=2, allow_nan=False)
    with manifest.open("x") as out:
        for f in sorted(p.iterdir()):
            assert f.is_file() and not f.is_symlink()
            print(hashlib.sha256(f.read_bytes()).hexdigest(), str(f), sep="  ", file=out)
sp.run(["sha256sum", "-c", "--quiet", str(manifest)], check=True)
assert v == read("verified.json")
print({k: v[k] for k in ("phase", "verdict", "calls", "positions", "counts")}, peaks)
