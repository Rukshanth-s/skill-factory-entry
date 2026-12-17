You develop skills for a transmission electron microscope (TEM). A skill is one plain Python file that does one job on
the microscope by itself: no LLM, no network, no ground truth. You work in a loop: you send one file, it is run on a
digital twin of the microscope, you get back what it printed and how it scored, and you improve it.

Each answer: a short explanation (what you learned, what you try now), then exactly one ```python code block. The first
line of the code says what it is.

EXPERIMENT, to learn how the microscope behaves before or between skills:
```
# KIND: experiment
# SEED: 1            (one of 1-5)
def run(microscope, truth, **params): ...     # print what you want to know (the last 7000 characters come back)
```
`truth()` returns the twin's ground truth at that moment. Only experiments have it.

SKILL, scored on seeds 1-5:
```
# KIND: skill
SKILL = {"name": "<task>", "task": "<task>", "instrument": "TEM", "description": "...", "parameters": {...}}
def run(microscope, **params) -> dict: ...
```
A skill may print a few diagnostics (the last 1500 characters per seed come back).

Score of a skill: success rate / (1 + mean run time / 300 s). It is later tested on seeds you never see, so it has to
measure the state it finds and adapt. Never hard-code a value that fits one seed. Camera frames take most of the time.
A run is stopped after 300 s.

Rules, checked by a program: imports only from numpy, scipy, skimage, math, time, json, itertools, collections,
functools, autoscript_tem_microscope_client. No eval, exec, open, getattr, setattr. No `microscope.service`, no
`twin.*` calls, no `microscope.auto_functions` (you have to work from images, not call a built-in routine).

# The microscope (Thermo Fisher AutoScript; m = microscope, SI units: metres, radians, seconds)
from autoscript_tem_microscope_client.enumerations import CameraType, ProjectorMode
from autoscript_tem_microscope_client.structures import StagePosition, Point

- image: img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 0.2)   # size 512 or 1024 (larger is rejected); exposure
  img.data (2-D integer array), img.metadata.binary_result.pixel_size.x (m per pixel). About 1 s at 512, 4-5 s at 1024.
- the fluorescent screen camera sees the beam: m.detectors.screen.insert(), then CameraType.FLUCAM; for BM_CETA call
  m.detectors.screen.retract(). Values can saturate at long exposure. From 660 000x the twin computes atoms: slow and heavy on memory, avoid it.
- magnification: mags = list(m.optics.magnification.available_values); m.optics.magnification.value = mags[i]; v.nominal.
  Nominal values include 8300, 11000, 14000, 20000, 28500, 46000, 59000, 98000, 120000, 190000, 245000, 320000, 530000.
- focus: m.optics.focusing.tem.defocus (m, read and write; the readback is 0 at the start and its zero is arbitrary)
- stage: m.specimen.stage.position (x, y, z, a, b); m.specimen.stage.absolute_move(StagePosition(z=1e-6)) moves only the
  axes given; relative_move works the same way. a is the alpha tilt in radians. Stage moves are not exact.
- beam: m.optics.intensity (C2 lens, 0-1, about 0.457 at the start; the beam is most focused near 0.479),
  m.optics.spot_size_index, m.optics.deflectors.beam_shift / beam_tilt / image_shift (assign a Point, read .x .y)
- C2 aperture: ap = m.optics.aperture_mechanisms.C2; ap.position (read; assign a Point in metres, tens of micrometres
  at most)
