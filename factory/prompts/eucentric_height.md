# Task: eucentric_height
Start: about 100 000x, gold particles on a holey carbon film. The specimen is 5-15 micrometres above or below the
eucentric height: the stage z at which tilting the stage does not move the image sideways.
The skill sets the stage z to the eucentric height. Success: abs(error) < 0.5 micrometres at the end.
In experiments truth()["eucentricZ_um"] is the true height error. At the start the objective is focused on the
eucentric plane, not on the specimen. Return the stage to zero tilt at the end. Parameters: none. Return any dict.
