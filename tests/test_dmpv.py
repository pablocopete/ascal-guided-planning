"""DMPV through the public API (fast instances only)."""

import pytest

from ascal_guided_planning import DMPV, DMPVConfig, DMPVExperimental, Environment, PDDLEnvironment

from conftest import benchmark_files


def test_presets_match_paper_configuration():
    sat, opt = DMPV.satisficing().config, DMPV.optimal().config
    assert (sat.tiers, sat.terminate_on, sat.planner, sat.border_export, sat.max_iterations) == (
        ("sound", "border", "complete"), "first-goal", "lama-first", "single", 500)
    assert (opt.tiers, opt.terminate_on, opt.planner, opt.certify_time_limit) == (
        ("border", "complete"), "hybrid-optimal", "hff", None)
    assert sat.post_run_checks and opt.post_run_checks


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError):
        DMPVConfig(tiers=("sound", "everything"))
    with pytest.raises(ValueError):
        DMPVConfig(planner="not-a-planner")
    with pytest.raises(ValueError):
        DMPVConfig(terminate_on="relaxed-optimal")  # dev-only mode, not exposed
    with pytest.raises(ValueError):
        DMPVConfig(tiers=("sound", "border"), terminate_on="hybrid-optimal")
    with pytest.raises(ValueError):
        DMPVConfig(planner_search="astar(lmcut()) extra")
    with pytest.raises(ValueError):
        DMPVConfig(max_iterations=0)
    with pytest.raises(TypeError):
        DMPV.optimal(certify_planner="lmcut")  # certification is fixed (LM-cut, then h^max)


def test_experimental_options_are_listed():
    alg = DMPV.satisficing(experimental=DMPVExperimental(ms_suffix=True))
    assert alg.config.experimental.enabled() == ["ms_suffix"]


@pytest.fixture(scope="module")
def blocks():
    return PDDLEnvironment(*benchmark_files("blocks", 0))


def test_satisficing_solves_with_valid_plan(blocks):
    r = DMPV.satisficing().solve(blocks.signature(), blocks, time_limit=600)
    assert r.solved and r.stop_reason == "goal" and not r.optimal
    state = blocks.initial_state()
    for action in r.plan:
        state = blocks.apply(state, action)
        assert state is not None
    assert blocks.is_goal(state)


def test_optimal_certifies(blocks):
    r = DMPV.optimal().solve(blocks.signature(), blocks, time_limit=600)
    assert r.solved and r.optimal and r.plan_source == "complete"


def test_log_file_has_aaai27_format(blocks, tmp_path):
    log = tmp_path / "run.log"
    DMPV.satisficing(max_iterations=3).solve(blocks.signature(), blocks, time_limit=120, log_file=log)
    text = log.read_text()
    assert "[online loop] wall" in text and "[interactions]" in text


class _AtomsOnly(Environment):
    def __init__(self, inner):
        self.inner = inner
        self.applies = 0

    def initial_state(self):
        return self.inner.initial_state()

    def is_goal(self, state):
        return self.inner.is_goal(state)

    def apply(self, state, action):
        self.applies += 1
        return self.inner.apply(state, action)


def test_user_environment(blocks):
    r = DMPV.satisficing().solve(blocks.signature(), _AtomsOnly(blocks), time_limit=600)
    assert r.solved


def test_interactions_count_every_action_and_nothing_else(blocks):
    """Without post-run checks, each environment action is one interaction."""
    env = _AtomsOnly(blocks)
    r = DMPV.satisficing(post_run_checks=False).solve(blocks.signature(), env, time_limit=600)
    assert r.solved and r.interactions == env.applies
    assert any(line.startswith("[plan_validation]") and "skipped" in line for line in r.stats["log"])


def test_interactions_match_log_with_post_run_checks(blocks):
    """The post-run checks execute extra actions that are not reported."""
    env = _AtomsOnly(blocks)
    r = DMPV.satisficing().solve(blocks.signature(), env, time_limit=600)
    logged = [line for line in r.stats["log"] if line.startswith("[interactions]")][-1]
    assert f'"gt_action_attempts": {r.interactions}' in logged
    assert env.applies > r.interactions


def test_hybrid_optimal_falls_back_to_feasible_plan(blocks):
    """If certification does not finish, the explore plan is returned, not optimal."""
    from ascal_guided_planning.algorithms import dmpv

    r = DMPV.optimal().solve(blocks.signature(), blocks, time_limit=600)
    raw = dict(r.stats["raw"], stop_reason="timeout", winning_plan=None,
               feasible_plan=r.stats["raw"]["winning_plan"], feasible_plan_source="border")
    out = dmpv._to_result(raw, DMPV.optimal().config, 1.0, feasible_valid=True)
    assert out.solved and not out.optimal and out.plan_source == "border" and out.plan == r.plan
    out = dmpv._to_result(raw, DMPV.optimal().config, 1.0, feasible_valid=None)
    assert not out.solved and out.plan is None


def test_unsolvable_only_claimed_from_the_complete_tier():
    """no_plan_complete is a proof only when the last tier is the complete model."""
    from ascal_guided_planning.algorithms import dmpv

    raw = {"winning_plan": None, "plan_source": None, "stop_reason": "no_plan_complete",
           "log_lines": [], "interactions": 3, "learner": None, "iterations": 1}
    full = dmpv._to_result(raw, DMPVConfig(), 1.0)
    assert full.proved_unsolvable and not full.solved
    partial = dmpv._to_result(raw, DMPVConfig(tiers=("sound", "border")), 1.0)
    assert not partial.proved_unsolvable
