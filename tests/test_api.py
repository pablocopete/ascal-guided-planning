"""Library API added for users: learner reuse, Result helpers, solve(), plug-ins."""

import json

import pytest

import toy
from ascal_guided_planning import (DHAStar, DMPV, DMPVConfig, DHAStarConfig,
                                   PDDLEnvironment, make_algorithm, solve)
from ascal_guided_planning.heuristics import Heuristic, goal_atoms
from ascal_guided_planning.io import read_plan
from ascal_guided_planning.learning.ascal import learner_for
from unified_planning.io import PDDLWriter

from conftest import benchmark_files


def _domain(problem) -> str:
    return PDDLWriter(problem).get_domain()


def _learned(learner) -> tuple:
    """The learned version space (compared as sets: printing order may differ)."""
    a = learner.ascal
    return (a.L_pre, a.U_pre, a.L_eff, a.U_eff)


@pytest.fixture(scope="module")
def trained():
    task = toy.task()
    r = DMPV.satisficing().solve(task, toy.Robot(task), time_limit=120)
    assert r.solved
    return r


# ---------------------------------------------------------------- learner
def test_learner_reports(trained):
    vs = trained.learner.version_space_size()
    assert set(vs) == {"move", "pick", "drop"} and all("total" in v for v in vs.values())
    assert isinstance(trained.learner.converged(), bool)


def test_for_task_copies_what_was_learned(trained):
    src = trained.learner
    other = toy.task(goal_room="hall", start="kitchen")
    copy = src.for_task(other)
    assert copy.task is other and copy is not src
    assert _learned(copy) == _learned(src)
    before = _domain(src.upper_border())
    r = DMPV.satisficing().solve(other, toy.Robot(other, "hall"), copy, time_limit=120)
    assert r.learner is copy
    assert _domain(src.upper_border()) == before  # the original is not modified


def test_for_task_rejects_another_domain(trained):
    blocks = PDDLEnvironment(*benchmark_files("blocks")).signature()
    with pytest.raises(ValueError, match="domain differs"):
        trained.learner.for_task(blocks)


def test_learner_for(trained):
    task = trained.learner.task
    assert learner_for(task, trained.learner) is trained.learner
    assert learner_for(task, None).task is task
    with pytest.raises(TypeError):
        learner_for(task, object())


@pytest.mark.parametrize("algorithm", [DMPV.satisficing(), DHAStar.optimal()])
def test_reuse_learner_on_another_problem(trained, algorithm):
    other = toy.task(goal_room="hall", start="kitchen")
    r = algorithm.solve(other, toy.Robot(other, "hall"), trained.learner, time_limit=120)
    assert r.solved and r.learner.task is other and r.learner is not trained.learner


# ----------------------------------------------------------------- result
def test_result_helpers(trained, tmp_path):
    r = trained
    assert r.summary().startswith(f"solved, cost {r.cost:g}")
    d = r.to_dict()
    json.dumps(d)
    assert d["plan"][0].startswith("(") and len(d["plan"]) == r.cost
    r.save_plan(tmp_path / "plan.txt")
    assert read_plan(tmp_path / "plan.txt") == r.plan
    r.save_model(tmp_path / "sound.pddl")
    assert "(:action move" in (tmp_path / "sound.pddl").read_text()
    r.save_model(tmp_path / "border.pddl", which="upper_border")
    with pytest.raises(ValueError):
        r.save_model(tmp_path / "x.pddl", which="nope")
    assert "stats" not in repr(r) and "learner" not in repr(r)


# ------------------------------------------------------------------ solve()
def test_make_algorithm_names():
    assert isinstance(make_algorithm("dmpv", "optimal"), DMPV)
    assert make_algorithm("DH-A*", "optimal").config.heuristic == "lmcut"
    assert make_algorithm("dh_astar", "satisficing", heuristic="hadd").config.heuristic == "hadd"
    with pytest.raises(ValueError):
        make_algorithm("bfs")
    with pytest.raises(ValueError):
        make_algorithm("dmpv", "fast")


def test_solve_on_pddl_matches_python_environment(tmp_path):
    """The same task through PDDLEnvironment and through a user Environment."""
    domain, problem = toy.pddl_files(tmp_path)
    via_pddl = solve(domain, problem, "dmpv", time_limit=120)
    task = toy.task()
    via_python = DMPV.satisficing().solve(task, toy.Robot(task), time_limit=120)
    assert via_pddl.solved and via_python.solved
    assert via_pddl.plan == via_python.plan
    assert via_pddl.interactions == via_python.interactions


# --------------------------------------------------------------- plug-ins
def test_dmpv_planner_engine(tmp_path):
    domain, problem = toy.pddl_files(tmp_path)
    r = solve(domain, problem, "dmpv", planner_engine="fast-downward-opt", time_limit=120)
    assert r.solved
    with pytest.raises(ValueError, match="not an installed"):
        solve(domain, problem, "dmpv", planner_engine="no-such-planner")
    with pytest.raises(ValueError, match="NEGATIVE_CONDITIONS"):
        solve(domain, problem, "dmpv", planner_engine="pyperplan")
    with pytest.raises(ValueError):
        DMPVConfig(planner_engine="fast-downward-opt", planner_alias="lama")
    with pytest.raises(ValueError):
        DMPVConfig(planner_engine_params={"x": 1})


class Zero(Heuristic):
    admissible = True

    def build(self, model):
        return lambda state: 0


class GoalCount(Heuristic):
    def build(self, model):
        goal = goal_atoms(model)
        return lambda state: len(goal - state)


def test_custom_heuristic(tmp_path):
    task = toy.task()
    reference = DHAStar.optimal().solve(task, toy.Robot(task), time_limit=120)
    zero = DHAStar.optimal(heuristic=Zero()).solve(task, toy.Robot(task), time_limit=120)
    assert zero.solved and zero.optimal and zero.cost == reference.cost
    log = tmp_path / "gc.log"
    gc = DHAStar.optimal(heuristic=GoalCount()).solve(task, toy.Robot(task), time_limit=120,
                                                      log_file=log)
    assert gc.solved and not gc.optimal  # not admissible: no optimality claim
    assert '"heuristic": "GoalCount()"' in log.read_text()


def test_heuristic_and_sound_planner_validation():
    with pytest.raises(TypeError):
        DHAStarConfig(heuristic=object())
    with pytest.raises(ValueError):
        DHAStarConfig(heuristic="h_ff")
    with pytest.raises(ValueError):
        DHAStarConfig(sound_planner="pyperplan")
    assert DHAStarConfig(heuristic=Zero()).admissible
    assert not DHAStarConfig(heuristic=GoalCount()).admissible


class _Watch(toy.Robot):
    """Records whether each call acts on the current state or the initial state."""

    def __init__(self, task):
        super().__init__(task)
        self.current, self.jumps = None, 0

    def apply(self, s, a):
        if self.current is not None and s not in (self.current, self.initial_state()):
            self.jumps += 1
        nxt = super().apply(s, a)
        self.current = s if nxt is None else nxt
        return nxt


@pytest.mark.parametrize("algorithm", [DMPV.satisficing(), DMPV.optimal()])
def test_dmpv_only_continues_or_resets(algorithm):
    """Documented: DMPV needs a system that can be reset, not one whose state can be set."""
    task = toy.task()
    env = _Watch(task)
    r = algorithm.solve(task, env, time_limit=120)
    assert r.solved and env.jumps == 0 and env.applies > 0
