"""A small invented task for fast tests: a robot carrying one parcel."""

from ascal_guided_planning import Atom, Environment, TaskSignature

DOMAIN = """
(define (domain delivery)
  (:types room package robot)
  (:predicates (at ?r - robot ?x - room) (in ?p - package ?x - room)
               (holding ?r - robot ?p - package) (free ?r - robot)
               (door ?x - room ?y - room))
  (:action move :parameters (?r - robot ?from - room ?to - room))
  (:action pick :parameters (?r - robot ?p - package ?x - room))
  (:action drop :parameters (?r - robot ?p - package ?x - room)))
"""


def problem(goal_room: str = "office", start: str = "hall") -> str:
    return f"""
(define (problem deliver) (:domain delivery)
  (:objects hall kitchen office - room  parcel - package  bot - robot)
  (:init (at bot {start}) (free bot) (in parcel kitchen)
         (door hall kitchen) (door kitchen hall) (door hall office) (door office hall))
  (:goal (and (in parcel {goal_room}))))
"""


def task(goal_room: str = "office", start: str = "hall") -> TaskSignature:
    return TaskSignature.from_pddl_text(DOMAIN, problem(goal_room, start), static_fluents=["door"])


class Robot(Environment):
    def __init__(self, task: TaskSignature, goal_room: str = "office"):
        self.task, self.goal_room, self.applies = task, goal_room, 0

    def initial_state(self):
        return self.task.initial_state

    def is_goal(self, s):
        return Atom("in", ("parcel", self.goal_room)) in s

    def apply(self, s, a):
        self.applies += 1
        if a.name == "move":
            r, x, y = a.args
            if Atom("at", (r, x)) in s and Atom("door", (x, y)) in s:
                return s - {Atom("at", (r, x))} | {Atom("at", (r, y))}
        elif a.name == "pick":
            r, p, x = a.args
            if {Atom("at", (r, x)), Atom("in", (p, x)), Atom("free", (r,))} <= s:
                return s - {Atom("in", (p, x)), Atom("free", (r,))} | {Atom("holding", (r, p))}
        elif a.name == "drop":
            r, p, x = a.args
            if {Atom("at", (r, x)), Atom("holding", (r, p))} <= s:
                return s - {Atom("holding", (r, p))} | {Atom("in", (p, x)), Atom("free", (r,))}
        return None


# The same dynamics as Robot, written as a full PDDL domain (for PDDLEnvironment).
FULL_DOMAIN = """
(define (domain delivery)
  (:requirements :strips :typing)
  (:types room package robot)
  (:predicates (at ?r - robot ?x - room) (in ?p - package ?x - room)
               (holding ?r - robot ?p - package) (free ?r - robot)
               (door ?x - room ?y - room))
  (:action move :parameters (?r - robot ?from - room ?to - room)
    :precondition (and (at ?r ?from) (door ?from ?to))
    :effect (and (not (at ?r ?from)) (at ?r ?to)))
  (:action pick :parameters (?r - robot ?p - package ?x - room)
    :precondition (and (at ?r ?x) (in ?p ?x) (free ?r))
    :effect (and (not (in ?p ?x)) (not (free ?r)) (holding ?r ?p)))
  (:action drop :parameters (?r - robot ?p - package ?x - room)
    :precondition (and (at ?r ?x) (holding ?r ?p))
    :effect (and (not (holding ?r ?p)) (in ?p ?x) (free ?r))))
"""


def pddl_files(directory, goal_room: str = "office", start: str = "hall"):
    """Write the full toy domain and a problem; return their paths."""
    domain, prob = directory / "domain.pddl", directory / "problem.pddl"
    domain.write_text(FULL_DOMAIN)
    prob.write_text(problem(goal_room, start))
    return domain, prob
