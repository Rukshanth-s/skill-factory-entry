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
| `demo.py` | runs one skill and shows the true error before and after |
| `results/` | the scorer's output on unseen seeds |
| `logs/twin_crash/` | a run in which the twin ran out of memory, so no skill was tested |
| `logs/<task>/` | every file the LLM wrote, and `log.json` with its results, tokens and times |

The LLM is Claude Opus 5.5 (`claude-opus-5-5`), called through the Claude Code CLI with all tools switched off.

## Results

All results below come from the challenge's scorer on seeds that were not used for development (`results/`).

| Skill | Development seeds | Unseen seeds | Mean time | Score |
|---|---|---|---|---|
| `tem_autofocus` | 5/5 | 5/5 (101-105) | 2.8 s | 0.99 |
| `eucentric_height` | 5/5 | 5/5 (101-105) | 2.5 s | 0.99 |
| `center_c2_aperture` | 5/5 | 5/5 (101-105) | 3.4 s | 0.99 |
| `raster_count` | 5/5 | 5/5 (101-105) | 11.4 s | 0.96 |
| `find_particles` | 6/6 | 10/10 (201-210) | 56.6 s | 0.84 |

The mean of these scores is **0.96**. It combines two sets of unseen seeds, because `find_particles` was developed in two
rounds:

| `find_particles` | Development seeds | Seeds 101-105 | Seeds 201-210 |
|---|---|---|---|
| Round 1 | 5/5 | 1/5 (overall score of all five skills: 0.82) | 6/10 |
| Round 2 | 6/6 | not run | 10/10 |

The development seeds of round 1 contain three of the six particle classes (three sizes, round or needle), and the four
failures were classes it had not seen. Round 2 uses one seed per class and asks for F1 of at least 0.70. In that round the
LLM found that some cubes give almost no signal when the specimen is flat, and that a 12 degree tilt makes them visible.

Development effort:

| Task | Experiments | Skill attempts | LLM calls | Tokens in / out | Twin time |
|---|---|---|---|---|---|
| `tem_autofocus` | 1 | 1 | 2 | 7536 / 5101 | 0.9 min |
| `eucentric_height` | 2 | 1 | 3 | 18125 / 9543 | 1.3 min |
| `center_c2_aperture` | 1 | 1 | 2 | 8152 / 5816 | 0.5 min |
| `raster_count` | 2 | 1 | 3 | 24760 / 18152 | 1.6 min |
| `find_particles`, round 1 | 5 | 4 | 9 | 291061 / 83372 | 14.6 min |
| `find_particles`, round 2 | 6 | 3 | 9 | 466036 / 108755 | 24.5 min |

The table leaves out the run in `logs/twin_crash/`.

## Limits

- The skills were tested on the digital twin only. Image directions and the size calibration of `find_particles` are
  constants measured on the twin, and have to be measured again on another microscope.
- `raster_count` counts from one frame that covers the whole region, so it does not stitch tiles.
- The prompts explain what each task means, for example that tilting at the eucentric height does not move the image. This
  hints at the method.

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

Watch one skill work:

```sh
python skill-factory-entry/demo.py tem_autofocus 101
```

Develop a skill (needs the `claude` command, logged in). Move `logs/<task>` away first to start again:

```sh
cd skill-factory-entry
python factory/factory.py develop tem_autofocus
python factory/factory.py develop find_particles --round2     # go on from the skill in skills/
python factory/factory.py report
```

The generated code runs on your computer. The checker limits what it can do, but it is not a security sandbox.
