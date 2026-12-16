(define (problem npuzzle_light_3)
(:domain n-puzzle-typed)
(:objects
p1 p2 p3 - position
t1 t2 - tile
)
(:init
(neighbor p1 p2)
(neighbor p2 p1)
(neighbor p2 p3)
(neighbor p3 p2)
(at t1 p1)
(at t2 p2)
(empty p3)
)
(:goal (and
(at t1 p2)
(at t2 p3)
))
)
