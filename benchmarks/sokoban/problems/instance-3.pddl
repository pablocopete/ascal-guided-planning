(define (problem sokoban_light_5)
(:domain typed-sokoban)
(:objects
l0 l1 l2 l3 l4 - LOC
right left - DIR
box0 - BOX
)
(:init
(adjacent l0 l1 right)
(adjacent l1 l0 left)
(adjacent l1 l2 right)
(adjacent l2 l1 left)
(adjacent l2 l3 right)
(adjacent l3 l2 left)
(adjacent l3 l4 right)
(adjacent l4 l3 left)
(at-robot l0)
(at box0 l1)
(clear l0)
(clear l2)
(clear l3)
(clear l4)
)
(:goal (at box0 l4))
)
