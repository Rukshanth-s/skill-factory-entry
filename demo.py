"""Run one finished skill on one seed and show the twin's ground truth before and after. No LLM is used.

    python demo.py [tem_autofocus | eucentric_height | center_c2_aperture] [seed] [pause in s]
"""
import contextlib
import io
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
from mlm3 import skills as bench  # noqa: E402

TRUTH = {"tem_autofocus": ("defocus_nm", "nm from focus", 50), "eucentric_height": ("eucentricZ_um", "um from the right height", 0.5),
         "center_c2_aperture": ("c2Aperture", "misalignment", 0.01)}


def main():
    task = sys.argv[1] if len(sys.argv) > 1 else "tem_autofocus"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 101
    pause = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0     # time to look at the start state
    key, unit, limit = TRUTH[task]
    skill = bench.load_skills(Path(__file__).parent / "skills")[task]
    m = bench.connect()
    params, truth = bench.prepare(m, task, seed)
    print("\n  Skill: %s     Seed: %d     LLM calls: 0\n" % (task, seed))
    print("  Before:  %10.3f %s" % (bench.metrics(m)[key], unit), flush=True)
    time.sleep(pause)
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        result = skill.run(m, **params)
    seconds = time.time() - t0
    ok, _ = bench.check(m, task, params, truth, result)
    print("  After:   %10.3f %s   (limit: %g)" % (bench.metrics(m)[key], unit, limit))
    print("  Time:    %10.1f s\n\n  %s\n" % (seconds, "PASS" if ok else "FAIL"))


if __name__ == "__main__":
    main()
