(define (domain floor-tile-domain)
 (:requirements :strips :typing)
 (:types robot tile color)
 (:predicates 
             (robot-at ?r - robot ?x - tile)
             (up ?x - tile ?y - tile)
             (down ?x - tile ?y - tile)
             (right ?x - tile ?y - tile)
             (left ?x - tile ?y - tile)
             (clear ?x - tile)
             (painted ?x - tile ?c - color)
             (robot-has ?r - robot ?c - color)
             (available-color ?c - color)
             (free-color ?r - robot)
 )
 (:action change-color
  :parameters ( ?param_1 - robot ?param_2 - color ?param_3 - color)
  :precondition (and (available-color ?param_2) (available-color ?param_3) (robot-has ?param_1 ?param_2) (robot-has ?param_1 ?param_3))
  :effect (and ))
 (:action paint-up
  :parameters ( ?param_1 - robot ?param_2_0 - tile ?param_3_0 - tile ?param_4 - color)
  :precondition (and (available-color ?param_4) (clear ?param_2_0) (down ?param_3_0 ?param_2_0) (robot-at ?param_1 ?param_3_0) (robot-has ?param_1 ?param_4) (up ?param_2_0 ?param_3_0))
  :effect (and (painted ?param_2_0 ?param_4) (not (clear ?param_2_0)) ))
 (:action paint-down
  :parameters ( ?param_1 - robot ?param_2_0 - tile ?param_3_0 - tile ?param_4 - color)
  :precondition (and (available-color ?param_4) (clear ?param_2_0) (down ?param_2_0 ?param_3_0) (robot-at ?param_1 ?param_3_0) (robot-has ?param_1 ?param_4) (up ?param_3_0 ?param_2_0))
  :effect (and (painted ?param_2_0 ?param_4) (not (clear ?param_2_0)) ))
 (:action move-up
  :parameters ( ?param_1 - robot ?param_2_0 - tile ?param_3_0 - tile)
  :precondition (and (clear ?param_3_0) (down ?param_2_0 ?param_3_0) (robot-at ?param_1 ?param_2_0) (up ?param_3_0 ?param_2_0))
  :effect (and (clear ?param_2_0) (robot-at ?param_1 ?param_3_0) (not (clear ?param_3_0)) (not (robot-at ?param_1 ?param_2_0)) ))
 (:action move-down
  :parameters ( ?param_1 - robot ?param_2_0 - tile ?param_3_0 - tile)
  :precondition (and (clear ?param_2_0) (clear ?param_3_0) (down ?param_2_0 ?param_2_0) (down ?param_2_0 ?param_3_0) (down ?param_3_0 ?param_2_0) (down ?param_3_0 ?param_3_0) (free-color ?param_1) (left ?param_2_0 ?param_2_0) (left ?param_2_0 ?param_3_0) (left ?param_3_0 ?param_2_0) (left ?param_3_0 ?param_3_0) (right ?param_2_0 ?param_2_0) (right ?param_2_0 ?param_3_0) (right ?param_3_0 ?param_2_0) (right ?param_3_0 ?param_3_0) (robot-at ?param_1 ?param_2_0) (robot-at ?param_1 ?param_3_0) (up ?param_2_0 ?param_2_0) (up ?param_2_0 ?param_3_0) (up ?param_3_0 ?param_2_0) (up ?param_3_0 ?param_3_0))
  :effect (and ))
 (:action move-right
  :parameters ( ?param_1 - robot ?param_2_0 - tile ?param_3_0 - tile)
  :precondition (and (clear ?param_2_0) (clear ?param_3_0) (down ?param_2_0 ?param_2_0) (down ?param_2_0 ?param_3_0) (down ?param_3_0 ?param_2_0) (down ?param_3_0 ?param_3_0) (free-color ?param_1) (left ?param_2_0 ?param_2_0) (left ?param_2_0 ?param_3_0) (left ?param_3_0 ?param_2_0) (left ?param_3_0 ?param_3_0) (right ?param_2_0 ?param_2_0) (right ?param_2_0 ?param_3_0) (right ?param_3_0 ?param_2_0) (right ?param_3_0 ?param_3_0) (robot-at ?param_1 ?param_2_0) (robot-at ?param_1 ?param_3_0) (up ?param_2_0 ?param_2_0) (up ?param_2_0 ?param_3_0) (up ?param_3_0 ?param_2_0) (up ?param_3_0 ?param_3_0))
  :effect (and ))
 (:action move-left
  :parameters ( ?param_1 - robot ?param_2_0 - tile ?param_3_0 - tile)
  :precondition (and (clear ?param_2_0) (clear ?param_3_0) (down ?param_2_0 ?param_2_0) (down ?param_2_0 ?param_3_0) (down ?param_3_0 ?param_2_0) (down ?param_3_0 ?param_3_0) (free-color ?param_1) (left ?param_2_0 ?param_2_0) (left ?param_2_0 ?param_3_0) (left ?param_3_0 ?param_2_0) (left ?param_3_0 ?param_3_0) (right ?param_2_0 ?param_2_0) (right ?param_2_0 ?param_3_0) (right ?param_3_0 ?param_2_0) (right ?param_3_0 ?param_3_0) (robot-at ?param_1 ?param_2_0) (robot-at ?param_1 ?param_3_0) (up ?param_2_0 ?param_2_0) (up ?param_2_0 ?param_3_0) (up ?param_3_0 ?param_2_0) (up ?param_3_0 ?param_3_0))
  :effect (and ))
)
