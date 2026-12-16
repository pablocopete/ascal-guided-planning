"""Connect a system that runs outside Python: a process spoken to over a pipe.

``manufacturing_cell.py`` plays the role of an external simulator (it could be
written in any language, or be a service behind an HTTP API). The environment
below only translates states and actions to and from its JSON protocol.

Every call to ``apply`` is one interaction with the real system. When those are
expensive, turn off ``post_run_checks`` (an extra replay of the final plan) and
compare ``result.interactions`` across algorithms.

Run:  python examples/03_external_program.py
"""

import json
import subprocess
import sys
from pathlib import Path

from ascal_guided_planning import DHAStar, DMPV, Atom, Environment, TaskSignature

ACTIONS = """
(define (domain cell)
  (:types part machine)
  (:predicates (waiting ?p - part) (idle ?m - machine) (in ?p - part ?m - machine)
               (cutter ?m - machine) (painter ?m - machine)
               (is-cut ?p - part) (is-painted ?p - part) (stored ?p - part))
  (:action load   :parameters (?p - part ?m - machine))
  (:action cut    :parameters (?p - part ?m - machine))
  (:action paint  :parameters (?p - part ?m - machine))
  (:action unload :parameters (?p - part ?m - machine))
  (:action store  :parameters (?p - part)))
"""

TASK = """
(define (problem two-parts) (:domain cell)
  (:objects part1 part2 - part  saw sprayer - machine)
  (:init (waiting part1) (waiting part2) (idle saw) (idle sprayer)
         (cutter saw) (painter sprayer))
  (:goal (and (stored part1) (stored part2))))
"""


class ManufacturingCell(Environment):
    """Talks to the external simulator through JSON lines."""

    def __init__(self, task: TaskSignature):
        self.task = task
        program = Path(__file__).with_name("manufacturing_cell.py")
        self.process = subprocess.Popen([sys.executable, str(program)], text=True,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.calls = 0

    def initial_state(self):
        return self.task.initial_state

    def is_goal(self, state):
        return {Atom("stored", ("part1",)), Atom("stored", ("part2",))} <= state

    def apply(self, state, action):
        self.calls += 1
        request = {"state": [[a.predicate, *a.args] for a in state],
                   "action": [action.name, *action.args]}
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        reply = json.loads(self.process.stdout.readline())
        if not reply["ok"]:
            return None
        return frozenset(Atom(f[0], tuple(f[1:])) for f in reply["state"])

    def close(self):
        self.process.stdin.close()
        self.process.wait()


task = TaskSignature.from_pddl_text(ACTIONS, TASK, static_fluents=["cutter", "painter"])
cell = ManufacturingCell(task)
try:
    for algorithm in (DMPV.satisficing(post_run_checks=False),
                      DHAStar.optimal(post_run_checks=False)):
        cell.calls = 0
        result = algorithm.solve(task, cell, time_limit=120)
        print(f"{type(algorithm).__name__:7}: {result.summary()}; "
              f"calls to the external program: {cell.calls}")
    for step in result.plan:
        print("   ", step)
finally:
    cell.close()
