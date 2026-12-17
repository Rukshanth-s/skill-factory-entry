# Task: raster_count
Start: 20 000x, gold particles on a holey carbon film. Parameter: region_nm = [x0, y0, x1, y1], 2 x 2 micrometres, up to a few
micrometres from the start position.
The skill images the region in tiles, stitches them and returns {"count": n}, the number of particles whose centre is inside
the region. Success: count error <= 15 %.
The region is in the frame the skill sees: stage readout plus position in the image at the start (find out the image axis
directions and rotation by experiment). Stage moves add an error, so register images against each other.
In experiments truth() is the list of all true particles in the region, in that frame: x_nm, y_nm, d_nm, aspect.
