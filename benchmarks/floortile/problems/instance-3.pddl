(define (problem floortile_light_4)
(:domain floor-tile)
(:objects
tile1 tile2 tile3 tile4 - tile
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
(up tile4 tile3)
(down tile3 tile4)
(clear tile2)
(clear tile3)
(clear tile4)
)
(:goal (and
(painted tile1 white)
(painted tile2 white)
(painted tile3 white)
))
)
