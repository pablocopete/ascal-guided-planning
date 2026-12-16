"""Connect your own system: a delivery robot simulated in plain Python.

You describe *what* exists (rooms, packages, the names and parameters of the
actions) in a small PDDL header, without preconditions or effects. The robot's
real behaviour lives only in ``DeliveryRobot.apply``; the library learns it by
trying actions.

Run:  python examples/02_python_simulator.py
"""

from ascal_guided_planning import DHAStar, DMPV, Atom, Environment, TaskSignature

# Vocabulary only: types, predicates, action names and parameters. No dynamics.
ACTIONS = """
(define (domain delivery)
  (:types room package robot)
  (:predicates (at ?r - robot ?x - room) (in ?p - package ?x - room)
               (holding ?r - robot ?p - package) (free ?r - robot)
               (door ?x - room ?y - room))
  (:action move :parameters (?r - robot ?from - room ?to - room))
  (:action pick :parameters (?r - robot ?p - package ?x - room))
  (:action drop :parameters (?r - robot ?p - package ?x - room)))
"""

# The task: objects, initial state and goal.
TASK = """
(define (problem deliver) (:domain delivery)
  (:objects hall kitchen office lab - room  parcel letter - package  bot - robot)
  (:init (at bot hall) (free bot) (in parcel kitchen) (in letter lab)
         (door hall kitchen) (door kitchen hall) (door hall office) (door office hall)
         (door office lab) (door lab office))
  (:goal (and (in parcel office) (in letter hall))))
"""


class DeliveryRobot(Environment):
    """The real system. Only this class knows what the actions do."""

    def __init__(self, task: TaskSignature):
        self.task = task

    def initial_state(self):
        return self.task.initial_state

    def is_goal(self, state):
        return {Atom("in", ("parcel", "office")), Atom("in", ("letter", "hall"))} <= state

    def apply(self, state, action):
        """Return the next state, or None if the action cannot be executed."""
        if action.name == "move":
            robot, src, dst = action.args
            if Atom("at", (robot, src)) in state and Atom("door", (src, dst)) in state:
                return state - {Atom("at", (robot, src))} | {Atom("at", (robot, dst))}
        elif action.name == "pick":
            robot, item, room = action.args
            needs = {Atom("at", (robot, room)), Atom("in", (item, room)), Atom("free", (robot,))}
            if needs <= state:
                return (state - {Atom("in", (item, room)), Atom("free", (robot,))}
                        | {Atom("holding", (robot, item))})
        elif action.name == "drop":
            robot, item, room = action.args
            if {Atom("at", (robot, room)), Atom("holding", (robot, item))} <= state:
                return (state - {Atom("holding", (robot, item))}
                        | {Atom("in", (item, room)), Atom("free", (robot,))})
        return None


# "door" never changes: declaring it static helps the learner.
task = TaskSignature.from_pddl_text(ACTIONS, TASK, static_fluents=["door"])
robot = DeliveryRobot(task)

result = DMPV.satisficing().solve(task, robot, time_limit=120)
print("DMPV  :", result.summary())

result = DHAStar.optimal().solve(task, robot, time_limit=120)
print("DH-A* :", result.summary())
for step in result.plan:
    print("   ", step)
