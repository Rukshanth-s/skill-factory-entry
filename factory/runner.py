"""Run one generated file on the TEM twin for one task and seed, and write the outcome as JSON.

Runs in its own process, so a skill that hangs or crashes cannot stop the factory.
usage: runner.py {skill|experiment} FILE TASK SEED OUT.json [PORT]
"""
import importlib.util
import json
import sys
import time
import traceback

from mlm3 import skills as bench


def ground_truth(m, task, params, truth):
    """What an experiment may look at while the factory learns. A delivered skill never gets this."""
    if task not in ("find_particles", "raster_count"):
        return bench.metrics(m)
    ox, oy = truth["offset_nm"]
    if task == "find_particles":
        cx, cy = truth["centre_nm"]
        sample, box = "MgO_Au_ZnO_powder", (cx - 3000, cy - 3000, cx + 3000, cy + 3000)
    else:
        sample, box = "Au_on_holey_carbon", params["region_nm"]
    ps = bench._particles(sample, box[0] + ox, box[1] + oy, box[2] + ox, box[3] + oy)
    return [{"x_nm": p["x_nm"] - ox, "y_nm": p["y_nm"] - oy, "d_nm": p["equivalent_diameter_nm"],
             "aspect": bench._aspect(p)} for p in ps]


def main():
    kind, path, task, seed, out = sys.argv[1:6]
    port = int(sys.argv[6]) if len(sys.argv) > 6 else 7524
    spec = importlib.util.spec_from_file_location("generated", path)
    mod = importlib.util.module_from_spec(spec)
    m = bench.connect(port)
    params, truth = bench.prepare(m, task, int(seed))
    params = json.loads(json.dumps(params, default=float))
    res = {"seed": int(seed), "ok": False, "error": None, "details": {}}
    t0 = time.time()
    result = {}
    try:
        spec.loader.exec_module(mod)
        if kind == "experiment":
            mod.run(m, lambda: ground_truth(m, task, params, truth), **params)
        else:
            result = mod.run(m, **params)
    except Exception:
        res["error"] = traceback.format_exc()[-1800:]
    res["seconds"] = round(time.time() - t0, 1)
    if kind == "skill":
        ok, details = bench.check(m, task, params, truth, result)
        res.update(ok=bool(ok), details=details)
    with open(out, "w") as f:
        json.dump(res, f, default=float)


if __name__ == "__main__":
    main()
