(define (domain bw_rand_8_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem_problem-domain-domain)
 (:requirements :strips :typing)
 (:predicates 
             (on ?x - object ?y - object)
             (on_table ?x - object)
             (clear ?x - object)
             (arm_empty)
             (holding ?x - object)
 )
 (:action pickup
  :parameters ( ?param_1 - object)
  :precondition (and (arm_empty) (clear ?param_1) (on_table ?param_1))
  :effect (and (holding ?param_1) (not (clear ?param_1)) (not (arm_empty)) (not (on_table ?param_1)) ))
 (:action putdown
  :parameters ( ?param_1 - object)
  :precondition (and (holding ?param_1))
  :effect (and (clear ?param_1) (arm_empty) (on_table ?param_1) (not (holding ?param_1)) ))
 (:action stack
  :parameters ( ?param_1 - object ?param_2 - object)
  :precondition (and (clear ?param_2) (holding ?param_1))
  :effect (and (arm_empty) (on ?param_1 ?param_2) (clear ?param_1) (not (clear ?param_2)) (not (holding ?param_1)) ))
 (:action unstack
  :parameters ( ?param_1 - object ?param_2 - object)
  :precondition (and (arm_empty) (clear ?param_1) (on ?param_1 ?param_2))
  :effect (and (holding ?param_1) (clear ?param_2) (not (on ?param_1 ?param_2)) (not (arm_empty)) (not (clear ?param_1)) ))
)
