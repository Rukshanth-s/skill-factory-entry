# AI Skill Factory for Autonomous Microscopy

**Challenge 3.13 · Rukshanth-s · Built with Claude Code · https://github.com/Rukshanth-s/skill-factory-entry**

**Goal.** An electron microscope needs routine setup before every experiment. We built a factory in which an LLM writes these
routines ("skills") by experimenting on a digital twin. The finished skills are plain Python and run without an LLM.

**How the factory works.** Claude Opus 5.5 sends one Python file at a time. An *experiment* may read the twin's ground truth, to
learn how the microscope behaves. A *skill* may not, and is scored. A checker rejects forbidden calls, including the vendor's
built-in auto functions, so every skill has to work from camera images. The file runs on the twin, and the result goes back to
the LLM for repair. The loop stops when all development seeds pass, or after 8 skill attempts.

**Results on unseen seeds**

| Skill | Method the LLM arrived at | Passed | Time | LLM calls |
|---|---|---|---|---|
| Autofocus | image shift between two beam tilts | 5/5 | 2.8 s | 2 |
| Eucentric height | image shift when the stage tilts | 5/5 | 2.5 s | 3 |
| C2 aperture centring | beam walk when the lens changes | 5/5 | 3.4 s | 2 |
| Particle counting | one defocused frame over the region | 5/5 | 11.4 s | 3 |
| Particle finding | phase maps at 12° specimen tilt | 10/10 | 56.6 s | 18 |

The mean score is 0.96. The first four skills were tested on seeds 101-105, and particle finding on seeds 201-210.

**What was hard.** The first particle-finding skill passed all 5 development seeds but only 1 of 5 unseen ones, which gave an
overall score of 0.82. The development seeds held only three of the six particle classes, and all four failures were classes it
had not seen. In a second round we used one seed per class and asked for a safety margin. The LLM then found that some
flat-lying cubes give almost no signal, and that tilting the specimen by 12° makes them visible. On a new set of ten seeds the
new skill passed 10/10, and the first one 6/10.

**What we learned about factories.** (1) The development seeds must cover every kind of case. (2) A pass with no margin is a
warning. (3) A score of zero can mean a broken test: in one run the twin ran out of memory, and the factory scored eight skills
that had never run. It now limits the twin's memory and restarts it.

**Limits.** Everything was tested on the twin, not on a real microscope. Some image directions and size calibrations are constants
measured on the twin. Our prompts explain what each task means, which hints at the method. The counting skill uses one frame
that covers the region, so it does not stitch tiles.
