(define (problem floortile_light_3)
(:domain floor-tile)
(:objects
tile1 tile2 tile3 - tile
robot0 - robot
white - color
)
(:init
(robot-at robot0 tile1)
(robot-has robot0 white)
(available-color white)
(up tile2 tile1)
(down tile1 tile2)
(up tile3 tile2)
(down tile2 tile3)
(clear tile2)
(clear tile3)
)
(:goal (and
(painted tile1 white)
(painted tile2 white)
))
)
