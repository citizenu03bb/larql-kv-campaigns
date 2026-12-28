"""Read-only with respect to the worker. Validate end-to-end before publishing local tables."""

import csv
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from audit import audit
from decision import decide

if not __debug__:
    raise SystemExit(2)


def load(p):
    return json.loads(Path(p).read_text())


def save(p, obj):
    file = Path(p)
    if file.exists():
        assert load(p) == obj
    else:
        file.write_text(
            json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )


def verify_manifest(*manifests):
    subprocess.run(["sha256sum", "-c", "--quiet", *manifests], check=True)


def register(file, files):
    if not Path(file).exists():
        with open(file, "x") as out:
            for path in sorted(files):
                assert path.is_file() and not path.is_symlink()
                print(
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                    str(path),
                    sep="  ",
                    file=out,
                )
    verify_manifest(file)


old = Path("../kv-continuation-v2")
assert (
    hashlib.sha256(Path("freeze.sha256").read_bytes()).hexdigest()
    == "1c1240d9afe1d2b3ceb3155a137f71cb808e27b275b55435ec472743f799ae92"
)
verify_manifest("freeze.sha256", "parents.sha256", "engine.sha256", "libs.sha256")
subprocess.run(
    ["sha256sum", "-c", "--quiet", "freeze.sha256", "run.sha256", "results.sha256"],
    cwd=old,
    check=True,
)
r1 = Path("../e4b-direct-ffn-r1")
subprocess.run(
    ["sha256sum", "-c", "--quiet", "freeze.sha256", "run.sha256", "results.sha256"],
    cwd=r1,
    check=True,
)
assert Path("decision.py").read_bytes() == (old / "decision.py").read_bytes()
tasks = load(old / "plan.json")
for q in tasks:
    if q["op"] == "prefill":
        q["op"] = "import"
assert tasks == load("plan.json")
start, rec, post, done = (
    load("run/" + k)
    for k in ("permission", "receipt.json", "post.json", "completed.json")
)
assert rec["rc"] == 0 and 0 < rec["elapsed"] <= 1800 and post["files"] == 17
assert (
    Path("freeze.sha256").stat().st_mtime
    < start["pre"]["time"]
    <= start["model_before"]
    < start["ready"]["time"]
    < rec["after"]["time"]
    < post["model_after"]
)
assert not start["ready"]["heavy"] and not any(
    x[1] == "kv" for x in rec["after"]["heavy"]
)
stats = Path("run/stats").read_text().splitlines()


def values(k):
    return [
        int(s.split("=")[1])
        for s in stats
        if s.startswith(k + "=") and s.split("=")[1].isdigit()
    ]


for key, cap in [("MemoryHigh", 22), ("MemoryMax", 24), ("MemorySwapMax", 8)]:
    assert set(values(key)) == {cap * 2**30}
peaks = [max(values(k)) for k in ("MemoryPeak", "MemorySwapPeak")]
assert peaks[0] <= 24 * 2**30 and peaks[1] <= 8 * 2**30
register("run.sha256", Path("run").iterdir())
v = audit()
assert v["imports"] == 26 and v["prefills"] == 0 and v["positions"] == v["decodes"]
assert v["decodes"] + len(v["skipped"]) == 234 and len(v["factors"]) == 128
assert done["counts"] == {"step": v["decodes"], "import": 26}
assert sorted(done["skipped"]) == v["skipped"] and done["tops"] == {
    k: s["top"] for k, s in v["scores"].items()
}
save("verified.json", v)
d = decide(v)
save("decision.json", d)
ref = load(old / "verified.json")
before = load(old / "decision.json")
assert decide(ref) == before
assert v == load(r1 / "verified.json") and d == load(r1 / "decision.json")
diffs = []
fields = ("eligible", "raw", "specific", "strict", "violations")
for f, item in before["forms"].items():
    for family in ("X", "L", "T"):
        if family not in item:
            continue
        for field in fields:
            orig, cur = item[family][field], d["forms"][f][family][field]
            if orig != cur:
                diffs.append([f, family, field, orig, cur])


def durations(root):
    events = [
        json.loads(s) for s in (root / "run/trace.jsonl").read_text().splitlines()
    ]
    out = {}
    for s, e in zip(events[::2], events[1::2], strict=True):
        name = e["name"]
        assert s["cmd"]["name"] == name
        if s["cmd"]["op"] == "step":
            out[name] = (e["time_ns"] - s["time_ns"]) / 1e6
    return out


def stats_ms(vs):
    x = np.array(list(vs), dtype=float)
    assert len(x) > 0 and np.isfinite(x).all()
    return {
        "n": len(x),
        "median": float(np.median(x)),
        "p95": float(np.percentile(x, 95)),
        "maximum": float(x.max()),
    }


def raw(root, name, suffix):
    return (root / "run" / (name + "." + suffix)).read_bytes()


ref_ms = durations(old)
cur_ms = durations(Path("."))
direct = {}
prep = []
for line in Path("run/run.log").read_text().splitlines():
    if line.startswith("direct "):
        _, key, ms, dq = line.split()
        assert key not in direct and float(ms) > 0 and float(dq) == 0
        direct[key] = (float(ms), 0.0)
    if line.startswith("prepare "):
        _, ms, size = line.split()
        assert int(size) == 2569011200 and float(ms) > 0
        prep.append(float(ms))
assert len(prep) == 1
assert list(direct) == list(cur_ms) and len(direct) == v["decodes"] <= 234
for k in cur_ms:
    for ext in ("f32", "before.kv", "kv"):
        assert raw(r1, k, ext) == raw(Path("."), k, ext), (k, ext)
assert set(ref_ms) - set(direct) == set(v["skipped"])
rows = []
t = Tokenizer.from_file(
    "/mnt/models/larql-vindexes/gemma-4-e4b-upstream-20260811-q4k.vindex/tokenizer.json"
)
for key, (elapsed, dq) in direct.items():
    is_tail = key.endswith(("_t3", "_t4"))
    stem = key[:-3] if is_tail else key
    ancestors = (
        [] if not is_tail else [stem] + ([stem + "_t3"] if key.endswith("_t4") else [])
    )
    same_ids = all(ref["scores"][k]["top"] == v["scores"][k]["top"] for k in ancestors)
    identical_input = raw(old, key, "before.kv") == raw(Path("."), key, "before.kv")
    assert is_tail or identical_input
    a, b = [np.frombuffer(raw(p, key, "f32"), dtype="<f4") for p in (old, Path("."))]
    base, new = ref["scores"][key], v["scores"][key]
    assert int(a.argmax()) == base["top"] and int(b.argmax()) == new["top"]
    delta = b.astype(float) - a
    rows.append(
        {
            "name": key,
            "tail": is_tail,
            "same_inputs": same_ids,
            "same_cache_in": identical_input,
            "same_cache_out": raw(old, key, "kv") == raw(Path("."), key, "kv"),
            "bits": a.tobytes() == b.tobytes(),
            "l2_rel": float(np.linalg.norm(delta) / np.linalg.norm(a.astype(float))),
            "abs_max": float(abs(delta).max()),
            "before": t.id_to_token(base["top"]),
            "after": t.id_to_token(new["top"]),
            "before_id": base["top"],
            "after_id": new["top"],
            "before_lead": base["lead"],
            "after_lead": new["lead"],
            "direct_ms": elapsed,
            "dequant_ms": dq,
            "old_trace_ms": ref_ms[key],
            "new_trace_ms": cur_ms[key],
        }
    )
assert sum(not r["tail"] for r in rows) == 170
summary = {}
for subset in ("main", "tails"):
    group = [r for r in rows if r["tail"] == (subset == "tails")]
    if not group:
        continue
    worst = max(group, key=lambda r: r["abs_max"])
    summary[subset] = {
        "n": len(group),
        "l2_rel": stats_ms(r["l2_rel"] for r in group),
        "abs_max": worst["abs_max"],
        "worst": worst["name"],
        "identical_logits": sum(r["bits"] for r in group),
        "identical_cache_out": sum(r["same_cache_out"] for r in group),
        "changed_inputs": [r["name"] for r in group if not r["same_inputs"]],
        "changed_winners": [
            r["name"] for r in group if r["before_id"] != r["after_id"]
        ],
    }
prior = load(r1 / "comparison.json")
normal = [k for k in direct if k not in prior["anchors"]]
r1_ms = durations(r1)
ms = stats_ms(el for el, _ in direct.values())
summary.update(
    calls=len(rows),
    elapsed_s=rec["elapsed"],
    peaks_bytes=peaks,
    skips=v["skipped"],
    prepare_ms=prep[0],
    tensor_bytes=2569011200,
    exact_vs_r1=True,
    amortized_ms=(prep[0] + sum(m for m, _ in direct.values())) / len(rows),
    after_first_ms=stats_ms(m for m, _ in list(direct.values())[1:]),
    first_ms=next(iter(direct.values()))[0],
    r1_trace_ms=stats_ms(r1_ms[k] for k in normal),
    direct_ms=ms,
    dequant_ms=stats_ms(dq for _, dq in direct.values()),
    residual_ms=stats_ms(el - dq for el, dq in direct.values()),
    dq_share=float(
        sum(q for _, q in direct.values()) / sum(x for x, _ in direct.values())
    ),
    new_trace_ms=stats_ms(cur_ms[k] for k in normal),
    old_trace_ms=stats_ms(ref_ms[k] for k in normal),
    verdict_differences=diffs,
    aggregates_match=d["groups"] == before["groups"],
    speed_target=ms["median"] <= 2000 and ms["median"] < prior["direct_ms"]["median"],
)
summary["decisions_match"] = not diffs and summary["aggregates_match"]
summary["functional_match"] = (
    summary["decisions_match"]
    and not v["skipped"]
    and all(r["before_id"] == r["after_id"] for r in rows)
)
summary["exact"] = summary["functional_match"] and all(
    r["bits"] and r["same_cache_out"] for r in rows
)
save("comparison.json", summary)
out = Path("metrics.tsv")
if out.exists():
    with out.open(newline="") as stream:
        assert list(csv.DictReader(stream, delimiter="\t")) == [
            {k: str(v) for k, v in row.items()} for row in rows
        ]
else:
    with out.open("x", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=rows[0], delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
print(json.dumps(summary, ensure_ascii=False))
