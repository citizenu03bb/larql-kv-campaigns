"""Model-free schedule rehearsal. All hybrid and fresh values are synthetic."""

from pathlib import Path
import tempfile, contextlib, json, shutil, struct
import numpy as np
from controller import run
from decision import decide
from audit import audit, cache

here = Path.cwd()
with tempfile.TemporaryDirectory() as tmp:
    t = Path(tmp) / "sandbox"
    t.mkdir()
    (t.parent / "kv-continuation-v2").symlink_to(
        here.parent / "kv-continuation-v2", target_is_directory=True
    )
    (t / "parents").symlink_to(here / "parents", target_is_directory=True)
    for k in ["inputs.json", "plan.json"]:
        shutil.copyfile(k, t / k)
    with contextlib.chdir(t):
        bank = {x["form"] + "_" + x["role"]: x for x in json.load(open("inputs.json"))}
        out = Path("run")
        out.mkdir()

        def pack(file, kv):
            with file.open("xb") as f:
                for (l, kind), mat in kv.items():
                    f.write(struct.pack("<II", l, mat.shape[1]))
                    f.write(mat.astype("<f4").tobytes())

        def send(q):
            name = q["name"]
            role = name[-1]
            form = q["form"]
            r = bank[form + "_A"]
            if q["op"] == "import":
                for ext in (".kv", ".f32"):
                    shutil.copyfile(Path("parents") / (name + ext), out / (name + ext))
                return
            if q["op"] == "prefill":
                kv = {
                    (l, k): np.repeat(
                        np.cumsum(bank[name]["ids"], dtype="<f4")[:, None],
                        1024 if l % 6 == 5 else 512,
                        axis=1,
                    )
                    for l in range(24)
                    for k in "KV"
                }
                top = bank[name]["t"] if role != "C" else 2000
            else:
                n = q["pos"]

                def read(p):
                    return cache(out / (p + ".kv"), n)

                if q["s"]:
                    x, y = read(q["s"]), read(q["p"])
                    pos = np.arange(n)
                    kv = {
                        k: np.where(
                            ((pos >= r["i"]) & (pos < r["j"]) & ((not q["split"]) or k[0] >= 12))[
                                :, None
                            ],
                            x[k],
                            y[k],
                        )
                        for k in x
                    }
                    if q["s"] == q["p"]:
                        pack(out / (name + ".before.kv"), kv)
                        old = out if form[0] in "GH" else Path("../kv-continuation-v2/run")
                        for ext in (".kv", ".f32"):
                            shutil.copyfile(old / (q["s"] + q["s"][-1] + ext), out / (name + ext))
                        return
                else:
                    kv = read(q["base"])
                pack(out / (name + ".before.kv"), kv)
                kv = {k: np.vstack([v, v[-1:]]) for k, v in kv.items()}
                top = 2001
                if name.endswith(("_AA", "_BB", "_IBA", "_IAB", "_XBA", "_XAB")):
                    top = bank[form + "_" + name[-2]]["target"][1]
            pack(out / (name + ".kv"), kv)
            z = np.zeros(262144, dtype="<f4")
            z[top] = 4
            z.tofile(out / (name + ".f32"))

        receipt = run(send)
        v = audit()
        assert (v["calls"], v["positions"], len(v["factors"])) == (118, 172, 80)
        assert decide(v)["transfer"]["strict"] == ["G1", "H1"]
        f = out / "G1_IBA.before.kv"
        backup = f.read_bytes()
        f.write_bytes((out / "G1_XBA.before.kv").read_bytes())
        try:
            audit()
        except ValueError as exc:
            assert "mismatch" in str(exc)
        else:
            raise AssertionError
        print(
            "PASS 26 imports, 6 synthetic prefills, 112 steps, two natural-token branches, full-subject substitution rejected"
        )
