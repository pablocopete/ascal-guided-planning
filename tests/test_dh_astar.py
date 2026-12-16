"""DH-A* through the public API (fast instances only)."""

import pytest

from ascal_guided_planning import DHAStar, DHAStarConfig, Environment, PDDLEnvironment

from conftest import benchmark_files


def test_presets_match_paper_configuration():
    opt, sat = DHAStar.optimal().config, DHAStar.satisficing().config
    assert (opt.heuristic, opt.weight, opt.use_g_cost, opt.resolved_prune(), opt.suffix_planning) == (
        "lmcut", 1.0, True, True, True)
    assert (sat.heuristic, sat.weight, sat.use_g_cost, sat.resolved_prune(), sat.suffix_planning) == (
        "hff", 1.0, False, False, True)


def test_options_override_preset():
    alg = DHAStar.optimal(heuristic="hmax", suffix_planning=False)
    assert alg.config.heuristic == "hmax" and not alg.config.suffix_planning
    assert DHAStar(DHAStarConfig(heuristic="hadd")).config.resolved_prune() is False


def test_unknown_option_is_rejected():
    with pytest.raises(TypeError):
        DHAStar.optimal(heuristc="lmcut")


def test_invalid_values_are_rejected():
    with pytest.raises(ValueError):
        DHAStarConfig(heuristic="not-a-heuristic")
    with pytest.raises(ValueError):
        DHAStarConfig(weight=0.5)
    with pytest.raises(ValueError):
        DHAStarConfig(max_iterations=-1)


@pytest.fixture(scope="module")
def blocks():
    return PDDLEnvironment(*benchmark_files("blocks", 2))


def test_optimal_preset_solves_and_certifies(blocks):
    r = DHAStar.optimal().solve(blocks.signature(), blocks, time_limit=300)
    assert r.solved and r.optimal and r.stop_reason in ("goal", "incumbent_optimal")
    assert r.cost == len(r.plan) and r.interactions >= r.failed_interactions > 0
    assert r.learner is not None and r.sound_model() is not None


def test_satisficing_preset_solves(blocks):
    r = DHAStar.satisficing().solve(blocks.signature(), blocks, time_limit=300)
    assert r.solved and not r.optimal


class _AtomsOnly(Environment):
    """A user-style environment: only the three abstract methods, atom states."""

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


def test_user_environment_gives_same_optimal_cost(blocks):
    reference = DHAStar.optimal().solve(blocks.signature(), blocks, time_limit=300)
    r = DHAStar.optimal().solve(blocks.signature(), _AtomsOnly(blocks), time_limit=300)
    assert r.solved and r.optimal and r.cost == reference.cost
    # the returned plan really works in the environment
    state = blocks.initial_state()
    for action in r.plan:
        state = blocks.apply(state, action)
        assert state is not None
    assert blocks.is_goal(state)


def test_interactions_count_every_action(blocks):
    """Without post-run checks, each environment action is one interaction."""
    env = _AtomsOnly(blocks)
    r = DHAStar.optimal(post_run_checks=False).solve(blocks.signature(), env, time_limit=300)
    assert r.solved and r.optimal and r.interactions == env.applies
