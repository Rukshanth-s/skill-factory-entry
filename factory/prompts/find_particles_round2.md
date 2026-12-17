## Second round
The skill below passed five seeds by a small margin, but failed on seeds it had not seen. Those five seeds held only
three of the six particle classes. In this round skills run on seeds 1, 2, 4, 12, 20 and 26 (use one of these as SEED in an
experiment), which cover all six:

| seed | size_nm | shape |
|---|---|---|
| 1 | 10-30 | needles |
| 2 | 20-60 | round |
| 4 | 40-120 | round |
| 12 | 10-30 | round |
| 20 | 40-120 | needles |
| 26 | 20-60 | needles |

On unseen seeds the weak classes were round 10-30 nm (too few matches) and needles 40-120 nm (about 40 true, 100 returned: too
many false ones). The skill is finished when F1 is at least 0.70 on all six seeds. Aim for methods that work for every class,
not for settings that fit these seeds. Keep the run time under about 90 s. The present skill:
