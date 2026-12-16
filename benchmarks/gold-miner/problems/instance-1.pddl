(define (problem goldminer_light_3)
(:domain gold-miner-typed)
(:objects
loc0 loc1 loc2 - LOC
)
(:init
(arm-empty)
(connected loc0 loc1)
(connected loc1 loc2)
(laser-at loc0)
(clear loc0)
(soft-rock-at loc1)
(clear loc2)
(gold-at loc2)
(robot-at loc0)
)
(:goal (holds-gold))
)
