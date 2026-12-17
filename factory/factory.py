"""AI skill factory: an LLM writes microscope skills, the twin tests them, the LLM repairs them.

    python factory/factory.py develop tem_autofocus      # draft, run, repair until it works
    python factory/factory.py report                     # summary table of all development runs

The loop for one task:
  1. the LLM answers with one Python file: an EXPERIMENT (may read the ground truth) or a SKILL (may not);
  2. the file is checked for forbidden calls and then run on the twin in a separate process;
  3. the printed output, the errors and the score go back to the LLM;
  4. stop when a skill passes every development seed, or when the budget is used up.
"""
import argparse
import ast
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROMPTS, LOGS, SKILLS = ROOT / "factory" / "prompts", ROOT / "logs", ROOT / "skills"
TASKS = ["tem_autofocus", "eucentric_height", "center_c2_aperture", "find_particles", "raster_count"]
DEV_SEEDS = [1, 2, 3, 4, 5]
# second round: one seed for each of the six particle classes (3 sizes x round or needle), and a margin above F1 = 0.6
ROUND2 = {"find_particles": {"seeds": [1, 2, 4, 12, 20, 26], "min_f1": 0.70}}
MAX_SKILLS, MAX_EXPERIMENTS = 8, 6
RUN_TIMEOUT_S = 300
MAX_FRAME = 1024                  # larger frames can take 6 GB of memory in the twin
TWIN_MEMORY = "4500M"
MODEL = "claude-opus-5-5"

ALLOWED_IMPORTS = {"numpy", "scipy", "skimage", "math", "time", "json", "itertools", "collections", "functools",
                   "autoscript_tem_microscope_client"}
FORBIDDEN_NAMES = {"eval", "exec", "compile", "open", "__import__", "globals", "getattr", "setattr", "vars"}
FORBIDDEN_ATTRIBUTES = {"service", "auto_functions", "configuration", "get_value", "set_value"}


def violations(code):
    """Rules a generated file breaks (empty list: fine)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as ex:
        return ["syntax error: %s" % ex]
    bad = []
    for n in ast.walk(tree):
        mods = [a.name for a in n.names] if isinstance(n, ast.Import) else \
            [n.module or ""] if isinstance(n, ast.ImportFrom) else []
        bad += ["import of %s" % x for x in mods if x.split(".")[0] not in ALLOWED_IMPORTS]
        if isinstance(n, ast.Name) and n.id in FORBIDDEN_NAMES:
            bad.append("use of %s" % n.id)
        if isinstance(n, ast.Attribute) and (n.attr in FORBIDDEN_ATTRIBUTES or n.attr.startswith("__")):
            bad.append("use of .%s" % n.attr)
        if isinstance(n, ast.Constant) and n.value in (2048, 4096):
            bad.append("frame size %d (largest allowed: %d)" % (n.value, MAX_FRAME))
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.startswith("twin."):
            bad.append("twin-only call %r" % n.value[:40])
    if not any(isinstance(n, ast.FunctionDef) and n.name == "run" for n in tree.body):
        bad.append("no top-level run() function")
    return sorted(set(bad))


def ask_llm(system, prompt):
    """One call of Claude through the Claude Code CLI, without tools, settings or project files."""
    cmd = ["claude", "-p", "--model", MODEL, "--tools", "", "--system-prompt", system, "--output-format", "json",
           "--no-session-persistence", "--safe-mode", "--strict-mcp-config", "--disable-slash-commands"]
    with tempfile.TemporaryDirectory() as empty:
        p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, cwd=empty, timeout=1200)
    if p.returncode:
        raise RuntimeError("claude failed: " + (p.stderr or p.stdout)[-800:])
    d = json.loads(p.stdout)
    if d.get("is_error"):
        raise RuntimeError("claude failed: " + str(d.get("result"))[:800])
    u = d["usage"]
    tokens_in = u["input_tokens"] + u.get("cache_creation_input_tokens", 0) + u.get("cache_read_input_tokens", 0)
    return d["result"], {"tokens_in": tokens_in, "tokens_out": u["output_tokens"],
                         "seconds": round(d["duration_ms"] / 1000, 1)}


def twin_is_up(port):
    with socket.socket() as s:
        s.settimeout(2)
        return s.connect_ex(("127.0.0.1", port)) == 0


def ensure_twin(port):
    """Start the twin if it is not running, with a memory limit where systemd is available."""
    if twin_is_up(port):
        return
    cmd = [sys.executable, "-m", "tem_twin3", "--engine", "python", "--no-browser", "--no-workbench", "--port", str(port)]
    if shutil.which("systemd-run"):
        cmd = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=" + TWIN_MEMORY, "-p", "MemorySwapMax=0"] + cmd
    with open(ROOT / "twin.log", "a") as log:
        subprocess.Popen(cmd, cwd=Path(os.environ["EDMORE"]) / "vendor" / "talos-twin", stdout=log, stderr=log,
                         env=dict(os.environ, TEM_TWIN_WAVE_CACHE="1"), start_new_session=True)
    for _ in range(60):
        time.sleep(1)
        if twin_is_up(port):
            time.sleep(3)
            return
    sys.exit("the twin does not start: see twin.log")


def run_on_twin(kind, path, task, seed, port):
    ensure_twin(port)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out.json"
        t0 = time.time()
        try:
            p = subprocess.run([sys.executable, str(ROOT / "factory" / "runner.py"), kind, str(path), task, str(seed),
                                str(out), str(port)], capture_output=True, text=True, timeout=RUN_TIMEOUT_S + 30)
            printed, err = p.stdout, p.stderr[-1500:]
        except subprocess.TimeoutExpired as ex:
            printed = (ex.stdout or b"").decode(errors="replace")
            err = "stopped: longer than %d s" % RUN_TIMEOUT_S
        if out.exists():
            res = json.loads(out.read_text())
        else:
            res = {"seed": seed, "ok": False, "error": err, "details": {}, "seconds": round(time.time() - t0, 1)}
    if not twin_is_up(port):
        res["ok"] = False
        res["error"] = "The twin crashed during this run (probably out of memory). It is restarted for the next run."
    res["printed"] = printed[-7000:] if kind == "experiment" else printed[-1500:]
    return res


def score(runs, n):
    """The bench's score: success rate / (1 + mean time / 300 s)."""
    return sum(r["ok"] for r in runs) / n / (1 + sum(r["seconds"] for r in runs) / len(runs) / 300)


def feedback(entry):
    if entry["violations"]:
        return "REJECTED, not run. Rules broken: " + "; ".join(entry["violations"])
    lines = []
    for r in entry["runs"]:
        head = "seed %d: " % r["seed"]
        if entry["kind"] == "skill":
            head += ("PASS" if r["ok"] else "FAIL") + " " + json.dumps(r["details"])
        lines.append(head + " (%.1f s)" % r["seconds"])
        if r["error"]:
            lines.append("error:\n" + r["error"])
        if r["printed"]:
            lines.append("printed:\n" + r["printed"])
    if entry["kind"] == "skill":
        lines.append("score on the development seeds: %.3f" % entry["score"])
    return "\n".join(lines)


def develop(task, port, round2=False):
    """round2: go on from the skill in skills/ with the seeds in ROUND2; the result goes to logs/<task>_round2/best.py."""
    folder = LOGS / (task + "_round2" if round2 else task)
    seeds = ROUND2[task]["seeds"] if round2 else DEV_SEEDS
    min_f1 = ROUND2[task]["min_f1"] if round2 else 0.0
    if (folder / "log.json").exists():
        sys.exit("%s exists: move it away to start a new development run" % folder)
    folder.mkdir(parents=True)
    system = (PROMPTS / "system.md").read_text()
    prompt = (PROMPTS / (task + ".md")).read_text()
    history, log, best = "", [], None
    if round2:
        prompt += "\n" + (PROMPTS / (task + "_round2.md")).read_text()
        prompt += "\n```python\n%s```\n" % (SKILLS / (task + ".py")).read_text()
    n_skill = n_exp = 0
    while n_skill < MAX_SKILLS:
        budget = "Left: %d skill attempts, %d experiments." % (MAX_SKILLS - n_skill, MAX_EXPERIMENTS - n_exp)
        reply, usage = ask_llm(system, "%s\n\n%s\n\n# Now\n%s Answer with one file." % (prompt, history, budget))
        found = re.search(r"```(?:python)?\s*\n(.*?)```", reply, re.S)
        code = found.group(1) if found else ""
        kind = "experiment" if re.search(r"^# *KIND: *experiment", code, re.M | re.I) else "skill"
        bad = violations(code) if code else ["no python code block in the answer"]
        if kind == "experiment":
            n_exp += 1
            if n_exp > MAX_EXPERIMENTS:
                bad.append("no experiments left: send a skill")
                n_skill += 1                                  # keeps the loop finite
        else:
            n_skill += 1
        k = len(log) + 1
        path = folder / ("%02d_%s.py" % (k, kind))
        path.write_text(code)
        entry = {"iteration": k, "kind": kind, "file": path.name, "llm": usage, "violations": bad, "runs": [],
                 "comment": re.sub(r"```.*?```", "", reply, flags=re.S).strip()}
        if not bad:
            wanted = re.search(r"^# *SEED: *(\d+)", code, re.M | re.I)
            seed = int(wanted.group(1)) if wanted and int(wanted.group(1)) in seeds else seeds[0]
            for s in ([seed] if kind == "experiment" else seeds):
                entry["runs"].append(run_on_twin(kind, path, task, s, port))
                if kind == "skill" and not round2 and sum(not r["ok"] for r in entry["runs"]) >= 3:
                    break                                     # clearly not working yet: save twin time
        if kind == "skill":
            entry["score"] = score(entry["runs"], len(seeds)) if entry["runs"] else 0.0
        log.append(entry)
        (folder / "log.json").write_text(json.dumps(
            {"task": task, "model": MODEL, "dev_seeds": seeds, "iterations": log}, indent=1))
        text = feedback(entry)
        history += "\n# Iteration %d (%s)\n%s\n```python\n%s```\n## Result\n%s\n" % (
            k, kind, entry["comment"], code, text)
        passed = sum(r["ok"] for r in entry["runs"]) if kind == "skill" else 0
        print("%s %02d %-10s %s" % (task, k, kind, "passed %d/%d score %.3f" % (passed, len(seeds), entry["score"])
              if kind == "skill" else "done"), bad or "", flush=True)
        done = passed == len(seeds) and all(r["details"].get("f1", 1.0) >= min_f1 for r in entry["runs"])
        if done or (passed and (best is None or entry["score"] > best)):
            best = entry["score"]
            SKILLS.mkdir(exist_ok=True)
            (folder / "best.py" if round2 else SKILLS / (task + ".py")).write_text(code)
        if done:
            break
    print("%s finished: best score %s" % (task, best), flush=True)


def report():
    print("| Task | Iterations | Experiments | Skill attempts | LLM calls | Tokens in / out | Twin time (min) | "
          "Best on development seeds |\n|---|---|---|---|---|---|---|---|")
    for task in TASKS + [t + "_round2" for t in ROUND2]:
        f = LOGS / task / "log.json"
        if not f.exists():
            continue
        data = json.loads(f.read_text())
        it = data["iterations"]
        skills = [e for e in it if e["kind"] == "skill"]
        best = max([sum(r["ok"] for r in e["runs"]) for e in skills] or [0])
        print("| `%s` | %d | %d | %d | %d | %d / %d | %.1f | %d/%d |" % (
            task, len(it), len(it) - len(skills), len(skills), len(it), sum(e["llm"]["tokens_in"] for e in it),
            sum(e["llm"]["tokens_out"] for e in it), sum(r["seconds"] for e in it for r in e["runs"]) / 60,
            best, len(data["dev_seeds"])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("develop")
    d.add_argument("task", choices=TASKS)
    d.add_argument("--port", type=int, default=7524)
    d.add_argument("--round2", action="store_true", help="go on from the finished skill with the seeds in ROUND2")
    sub.add_parser("report")
    a = ap.parse_args()
    develop(a.task, a.port, a.round2) if a.cmd == "develop" else report()
