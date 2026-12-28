"""One fixed schedule. All commands are debited before dispatch. No direct model imports."""

from pathlib import Path
from collections import Counter
import os, json, time, subprocess
import numpy as np

if not __debug__:
    raise RuntimeError
V = "/mnt/models/larql-vindexes/gemma-4-e4b-upstream-20260811-q4k.vindex"
root = Path("run")


def append(log, **d):
    print(json.dumps(dict(**d, time_ns=time.time_ns())), file=log, flush=True)
    os.fsync(log.fileno())


def run(exchange):
    tasks = json.loads(Path("plan.json").read_text())
    assert Counter(c["op"] for c in tasks) == {"import": 26, "step": 112, "prefill": 6}
    completed = {}
    skipped = set()
    counts = Counter()

    def raw(name, ext):
        return (root / (name + ext)).read_bytes()

    with (root / "trace.jsonl").open("x") as log:
        for c in tasks:
            name = c["name"]
            op = c["op"]
            assert name not in completed
            if op == "step" and c["token"] is None:
                base = c["base"]
                if base in skipped or completed[base] in (1, 106):
                    assert name.endswith(("_t3", "_t4")), "STOP_EOS_PREFILL"
                    skipped.add(name)
                    continue
                c["token"] = completed[base]
            counts[op] += 1
            assert counts[op] <= {"prefill": 6, "step": 112, "import": 26}[op]
            append(log, event="start", cmd=c)
            exchange(c)
            z = np.frombuffer(raw(name, ".f32"), dtype="<f4")
            assert len(z) == 262144 and np.isfinite(z).all() and np.abs(z).max() <= 30
            if op == "import":
                for ext in (".kv", ".f32"):
                    assert raw(name, ext) == Path("parents", name + ext).read_bytes()
            if op == "step":
                if c["s"] is None:
                    assert raw(name, ".before.kv") == raw(c["base"], ".kv")
                elif c["s"] == c["p"]:
                    ref = c["s"] + c["s"][-1]
                    assert raw(name, ".before.kv") == raw(c["s"], ".kv")
                    for ext in (".kv", ".f32"):
                        refdir = root if ref[0] in "GH" else Path("../kv-continuation-v2/run")
                        assert raw(name, ext) == (refdir / (ref + ext)).read_bytes()
            completed[name] = int(z.argmax())
            append(log, event="done", name=name, top=completed[name])
    assert len(completed) + len(skipped) == len(tasks)
    return dict(counts=counts, skipped=sorted(skipped), tops=completed)


if __name__ == "__main__":
    assert (root / "permission").is_file() and not (root / "trace.jsonl").exists()
    with subprocess.Popen(
        ["./kv", V, "run"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
    ) as proc:

        def exchange(c):
            print(json.dumps(c), file=proc.stdin, flush=True)
            ack = json.loads(proc.stdout.readline())
            assert ack == dict(name=c["name"], ok=True), ack

        result = run(exchange)
        proc.stdin.close()
        assert proc.wait() == 0
    with (root / "completed.json").open("x") as f:
        json.dump(result, f, indent=2)
    print(result["counts"])
