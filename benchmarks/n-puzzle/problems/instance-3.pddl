(define (problem npuzzle_light_5)
(:domain n-puzzle-typed)
(:objects
p1 p2 p3 p4 p5 - position
t1 t2 t3 t4 - tile
)
(:init
(neighbor p1 p2)
(neighbor p2 p1)
(neighbor p2 p3)
(neighbor p3 p2)
(neighbor p3 p4)
(neighbor p4 p3)
(neighbor p4 p5)
(neighbor p5 p4)
(at t1 p1)
(at t2 p2)
(at t3 p3)
(at t4 p4)
(empty p5)
)
(:goal (and
(at t1 p2)
(at t2 p3)
(at t3 p4)
(at t4 p5)
))
)
