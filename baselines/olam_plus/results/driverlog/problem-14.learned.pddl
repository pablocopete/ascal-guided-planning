(define (domain dlog_3_3_3_problem_problem-domain-domain)
 (:requirements :strips :typing)
 (:types
    location locatable - object
    driver truck obj - locatable
 )
 (:predicates 
             (at_ ?obj - locatable ?loc - location)
             (in ?obj1 - obj ?obj_0 - truck)
             (driving ?d - driver ?v - truck)
             (link ?x - location ?y - location)
             (path ?x - location ?y - location)
             (empty ?v - truck)
 )
 (:action load_truck
  :parameters ( ?param_1 - obj ?param_2 - truck ?param_3 - location)
  :precondition (and (at_ ?param_1 ?param_3) (at_ ?param_2 ?param_3))
  :effect (and (in ?param_1 ?param_2) (not (at_ ?param_1 ?param_3)) ))
 (:action unload_truck
  :parameters ( ?param_1 - obj ?param_2 - truck ?param_3 - location)
  :precondition (and (at_ ?param_2 ?param_3) (in ?param_1 ?param_2))
  :effect (and (at_ ?param_1 ?param_3) (not (in ?param_1 ?param_2)) ))
 (:action board_truck
  :parameters ( ?param_1_0 - driver ?param_2 - truck ?param_3 - location)
  :precondition (and (at_ ?param_1_0 ?param_3) (at_ ?param_2 ?param_3) (empty ?param_2))
  :effect (and (driving ?param_1_0 ?param_2) (not (empty ?param_2)) (not (at_ ?param_1_0 ?param_3)) ))
 (:action disembark_truck
  :parameters ( ?param_1_0 - driver ?param_2 - truck ?param_3 - location)
  :precondition (and (at_ ?param_2 ?param_3) (driving ?param_1_0 ?param_2))
  :effect (and (at_ ?param_1_0 ?param_3) (empty ?param_2) (not (driving ?param_1_0 ?param_2)) ))
 (:action drive_truck
  :parameters ( ?param_1_1 - truck ?param_2_0 - location ?param_3 - location ?param_4 - driver)
  :precondition (and (at_ ?param_1_1 ?param_2_0) (driving ?param_4 ?param_1_1) (link ?param_2_0 ?param_3) (link ?param_3 ?param_2_0) (path ?param_2_0 ?param_3) (path ?param_3 ?param_2_0))
  :effect (and (at_ ?param_1_1 ?param_3) (not (at_ ?param_1_1 ?param_2_0)) ))
 (:action walk
  :parameters ( ?param_1_0 - driver ?param_2_0 - location ?param_3 - location)
  :precondition (and (at_ ?param_1_0 ?param_2_0) (link ?param_2_0 ?param_3) (link ?param_3 ?param_2_0) (path ?param_2_0 ?param_3) (path ?param_3 ?param_2_0))
  :effect (and (at_ ?param_1_0 ?param_3) (not (at_ ?param_1_0 ?param_2_0)) ))
)
