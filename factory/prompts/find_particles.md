# Task: find_particles
Start: 20 000x, a powder of MgO cubes, round Au particles and ZnO needles. Parameters: size_nm = [min, max] (equivalent
diameter; min is 10, 20 or 40 and max is 3 x min) and aspect = [min, max] (length / width: [1.0, 1.6] round, or [3.0, 50.0] needles).
The skill returns {"positions_nm": [[x, y], ...]}: the centres of all matching particles within 3 micrometres in x and in y
of the stage position at the start. Success: F1 >= 0.6. A position matches when it is within 0.5 x size + 5 nm of the particle.
Positions are in the frame the skill sees: stage readout plus position in the image at the start (find out the image axis
directions and rotation by experiment). Stage moves add an error, so register images against each other.
In experiments truth() is the list of all true particles in the area, in that frame: x_nm, y_nm, d_nm, aspect.
