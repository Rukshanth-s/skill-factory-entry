# AI skill factory for autonomous microscopy

Entry for challenge 3.13 of the ML in Microscopy Hackathon 3. An LLM develops microscope skills on a digital twin of
a transmission electron microscope. The finished skills are plain Python files that run without any LLM.

## How it works

1. The LLM sends one Python file: an **experiment**, which may read the twin's ground truth to learn how the
   microscope behaves, or a **skill**, which may not.
2. A checker parses the file and rejects forbidden calls: twin-only calls, the vendor's built-in `auto_functions`,
   file access and imports outside a short list.
3. The file runs on the twin in a separate process with a time limit.
4. The printed output, errors and score go back to the LLM, which repairs the skill.
5. The loop stops when a skill passes all five development seeds, or after 8 skill attempts.

| Path | Content |
|---|---|
| `skills/` | the finished skills, one file per task |
| `factory/factory.py` | the loop, the checker and the summary report |
| `factory/runner.py` | runs one file on the twin for one seed |
| `factory/prompts/` | the system prompt and one prompt per task |
| `logs/<task>/` | every file the LLM wrote, and `log.json` with its results, tokens and times |

The LLM is Claude Opus 5.5 (`claude-opus-5-5`), called through the Claude Code CLI with all tools switched off.

## Setup

Python 3.12 on Linux. Run these in the folder that contains this repository:

```sh
git clone https://github.com/christophys/MLM3_Challenges
git clone https://github.com/ben-mengz/EDMORE
python3.12 -m venv .venv && . .venv/bin/activate
pip install numpy scipy numba pyyaml h5py matplotlib pillow scikit-image opencv-python-headless websockets
pip install EDMORE/vendor/talos-twin/wheels/*.whl
export EDMORE=$PWD/EDMORE PYTHONPATH=$PWD/MLM3_Challenges
```

Start the twin in its own terminal and leave it running:

```sh
cd EDMORE/vendor/talos-twin && python -m tem_twin3 --engine python --no-browser --no-workbench
```

## Run

Score the finished skills (no LLM needed):

```sh
python -m mlm3.skills skill-factory-entry/skills --seeds 5 --first-seed 101
```

Develop a skill (needs the `claude` command, logged in). Move `logs/<task>` away first to start again:

```sh
cd skill-factory-entry
python factory/factory.py develop tem_autofocus
python factory/factory.py report
```

The generated code runs on your computer. The checker limits what it can do, but it is not a security sandbox.
