"""One-shot phase service, locked across worktrees. Run from the frozen private directory."""

from pathlib import Path
import fcntl
import json
import os
import subprocess as sp
import sys
import time
import uuid

if not __debug__:
    raise SystemExit(2)
root = Path(__file__).resolve().parent
assert Path.cwd() == root
phase = "run"
assert len(sys.argv) == 1
out = Path(phase)
assert not out.exists()
model = Path("/mnt/models/larql-vindexes/gemma-4-e4b-upstream-20260811-q4k.vindex")
py = "/home/pat/Projects/pokeprice/.venv/bin/python"
os.umask(0o077)


def host(require_free=True):
    mem = {
        s.split(":")[0]: int(s.split()[1])
        for s in Path("/proc/meminfo").read_text().splitlines()
        if s.startswith(("MemAvailable:", "SwapFree:"))
    }
    processes = sp.check_output(
        ["ps", "-eo", "pid,comm,rss", "--no-headers"], text=True
    )
    busy = []
    for line in processes.splitlines():
        p, rest = line.strip().split(None, 1)
        c, rss = rest.rsplit(None, 1)
        if (
            c.startswith(
                (
                    "kv_continuation",
                    "r1_capture",
                    "m2b",
                    "m2c",
                    "m1b",
                    "larql",
                    "multitoken",
                    "llama-server",
                    "terminal_residu",
                    "rustc",
                    "cargo",
                )
            )
            or c == "kv"
            or int(rss) > 1800000
        ):
            busy.append([int(p), c, int(rss)])
    if require_free:
        assert (
            not busy
            and mem["MemAvailable"] >= 24 * 1024**2
            and mem["SwapFree"] >= 7 * 1024**2
            and mem["MemAvailable"] + mem["SwapFree"] >= 32 * 1024**2
        ), (busy, mem)
    return dict(time=time.time(), memory_kib=mem, heavy=busy)


def check_inputs():
    sp.run(
        [
            "sha256sum",
            "-c",
            "--quiet",
            "freeze.sha256",
            "parents.sha256",
            "engine.sha256",
            "libs.sha256",
        ],
        check=True,
    )
    sp.run(
        ["sha256sum", "-c", "--quiet", "run.sha256", "results.sha256", "freeze.sha256"],
        cwd="../e4b-direct-ffn-r1",
        check=True,
    )
    sp.run(
        ["sha256sum", "-c", "--quiet", "run.sha256", "results.sha256", "freeze.sha256"],
        cwd="../kv-continuation-v2",
        check=True,
    )


def check_model():
    items = Path("model.sha256").read_text().splitlines()
    assert len(items) == 17 and set(model.iterdir()) == {
        Path(s.split()[1]) for s in items
    }
    sp.run(["sha256sum", "--quiet", "-c", "model.sha256"], check=True)
    return time.time()


def write(file, obj):
    with (out / file).open("x") as f:
        json.dump(obj, f, indent=2)


with (root.parent / "exploratory-natural-fact-edit/.heavy-model.lock").open(
    "a"
) as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert not out.exists()
    check_inputs()
    pre = host()
    print(phase, "checking all model files", flush=True)
    before = check_model()
    unit = "larql-ffnr2-" + phase.lower() + "-" + uuid.uuid4().hex[:10]
    cmd = [
        "systemd-run",
        "--user",
        "--wait",
        "--collect",
        "--pipe",
        "--unit=" + unit,
        "--working-directory=" + str(root),
        "--property=MemoryHigh=22G",
        "--property=MemoryMax=24G",
        "--property=MemorySwapMax=8G",
        "--property=RuntimeMaxSec=1790",
        "--property=TimeoutStopSec=5",
        "--property=UMask=0077",
        "/usr/bin/env",
        "-i",
        "HOME=/home/pat",
        "PATH=/usr/bin:/bin",
        "LANG=C.UTF-8",
        "OPENBLAS_NUM_THREADS=1",
        "RAYON_NUM_THREADS=10",
        "TOKENIZERS_PARALLELISM=false",
        py,
        "-B",
        "controller.py",
        phase,
    ]
    check_inputs()
    ready = host()
    out.mkdir(mode=0o700)
    write(
        "permission",
        dict(cmd=cmd, unit=unit, pre=pre, model_before=before, ready=ready),
    )
    print(unit, "starting", flush=True)
    start = time.monotonic()
    with (out / "run.log").open("x") as log, (out / "stats").open("x") as stats:
        proc = sp.Popen(cmd, stdout=log, stderr=sp.STDOUT)
        while proc.poll() is None:
            try:
                proc.wait(timeout=5)
            except sp.TimeoutExpired:
                print(round(time.monotonic() - start, 2), file=stats, flush=True)
                sp.run(
                    [
                        "systemctl",
                        "--user",
                        "show",
                        unit + ".service",
                        "-p",
                        "MainPID,ActiveState,MemoryCurrent,MemoryPeak,MemorySwapCurrent,MemorySwapPeak,MemoryMax,MemorySwapMax,MemoryHigh",
                    ],
                    stdout=stats,
                    stderr=stats,
                )
    seconds = time.monotonic() - start
    post = host(False)
    write("receipt.json", dict(rc=proc.returncode, elapsed=seconds, after=post))
    print(
        phase,
        "service exit",
        proc.returncode,
        round(seconds, 2),
        "s, verifying integrity",
        flush=True,
    )
    assert not any(c in ("kv", "kv_continuation") for _, c, _ in post["heavy"])
    after = check_model()
    check_inputs()
    write("post.json", dict(model_after=after, files=17))
    assert proc.returncode == 0 and seconds <= 1800
