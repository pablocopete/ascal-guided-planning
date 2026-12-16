(define (problem sokoban_light_3)
(:domain typed-sokoban)
(:objects
l0 l1 l2 - LOC
right left - DIR
box0 - BOX
)
(:init
(adjacent l0 l1 right)
(adjacent l1 l0 left)
(adjacent l1 l2 right)
(adjacent l2 l1 left)
(at-robot l0)
(at box0 l1)
(clear l0)
(clear l2)
)
(:goal (at box0 l2))
)
