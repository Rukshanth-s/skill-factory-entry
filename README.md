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
| `logs/twin_crash/` | a run in which the twin ran out of memory, so no skill was tested |
| `logs/<task>/` | every file the LLM wrote, and `log.json` with its results, tokens and times |

The LLM is Claude Opus 5.5 (`claude-opus-5-5`), called through the Claude Code CLI with all tools switched off.

## Results

The challenge's scorer on five seeds that were not used for development (`results/`). Overall score: **0.82**.

| Skill | Development seeds 1-5 | Unseen seeds 101-105 | Mean time | Score |
|---|---|---|---|---|
| `tem_autofocus` | 5/5 | 5/5 | 2.8 s | 0.99 |
| `eucentric_height` | 5/5 | 5/5 | 2.5 s | 0.99 |
| `center_c2_aperture` | 5/5 | 5/5 | 3.4 s | 0.99 |
| `raster_count` | 5/5 | 5/5 | 11.4 s | 0.96 |
| `find_particles` | 5/5 | 1/5 | 55.6 s | 0.17 |

`find_particles` does not generalise: it passed the development seeds by a small margin only (F1 0.62-0.69, limit 0.60). The four failures are particle classes that
the development seeds do not contain: 10-30 nm round particles and 40-120 nm needles.
`raster_count` counts from one frame that covers the whole region, so it does not stitch tiles.

Development effort:

| Task | Experiments | Skill attempts | LLM calls | Tokens in / out | Twin time |
|---|---|---|---|---|---|
| `tem_autofocus` | 1 | 1 | 2 | 7536 / 5101 | 0.9 min |
| `eucentric_height` | 2 | 1 | 3 | 18125 / 9543 | 1.3 min |
| `center_c2_aperture` | 1 | 1 | 2 | 8152 / 5816 | 0.5 min |
| `raster_count` | 2 | 1 | 3 | 24760 / 18152 | 1.6 min |
| `find_particles` | 5 | 4 | 9 | 291061 / 83372 | 14.6 min |

The table leaves out the run in `logs/twin_crash/`.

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

The factory starts the twin itself. To only score the skills, start it in its own terminal and leave it running:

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
