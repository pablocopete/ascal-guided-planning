"""ASCALLearner must learn exactly what the AAAI-27 LearnerModule learns."""

import pytest
from unified_planning.io import PDDLWriter

from ascal_guided_planning import ASCALLearner, GroundAction, PDDLEnvironment, Transition
from ascal_guided_planning.environment import StateCodec

from aaai27_reference import LearnerModule  # AAAI-27 reference, copied verbatim
from conftest import benchmark_files, random_probes


def _domain_text(problem) -> str:
    return PDDLWriter(problem).get_domain()


@pytest.mark.parametrize("seed", [0, 1])
def test_same_models_as_aaai27(domain, seed):
    env = PDDLEnvironment(*benchmark_files(domain))
    probes = random_probes(env, 120, seed=seed)
    reference = LearnerModule(env.ground_truth)          # built from the true problem
    learner = ASCALLearner(env.signature())              # built from the signature only
    for batch_start in range(0, len(probes), 20):         # several batches, as in a run
        batch = probes[batch_start:batch_start + 20]
        reference.ingest_probes(batch)
        learner.update_up(batch)
        # AAAI-27's LearnerModule.complete_model() is the compact upper border
        assert _domain_text(learner.upper_border()) == _domain_text(reference.complete_model())
    assert _domain_text(learner.sound_model()) == _domain_text(reference.sound_model())
    assert _domain_text(learner.border_model()) == _domain_text(reference._learner.upper_border_single())
    assert _domain_text(learner.border_model(split=True, cap=4)) == _domain_text(
        reference._learner.upper_border_split(max_completions_per_hp=4))
    assert learner.border_signature() == reference.border_signature()


def test_atom_update_equals_up_update(domain):
    env = PDDLEnvironment(*benchmark_files(domain))
    codec = StateCodec(env.signature())
    probes = random_probes(env, 60, seed=3)
    a, b = ASCALLearner(env.signature()), ASCALLearner(env.signature())
    a.update_up(probes)
    b.update(
        Transition(codec.to_atoms(pre), GroundAction(name, tuple(str(p) for p in params)),
                   None if post is None else codec.to_atoms(post))
        for pre, name, params, post, _ in probes
    )
    assert _domain_text(a.upper_border()) == _domain_text(b.upper_border())
    assert _domain_text(a.sound_model()) == _domain_text(b.sound_model())


TOY_DOMAIN = """(define (domain toy) (:requirements :strips :typing) (:types obj)
  (:predicates (on ?x - obj) (off ?x - obj))
  (:action flip :parameters (?x - obj) :precondition (off ?x)
     :effect (and (on ?x) (not (off ?x)))))"""
TOY_PROBLEM = """(define (problem toy-1) (:domain toy) (:objects a b - obj)
  (:init (off a) (off b)) (:goal (and (on a) (on b))))"""


def test_complete_model_is_the_full_version_space(tmp_path):
    """complete_model() is ascal's version space; upper_border() the compact border.

    A toy domain: on the benchmarks the full version space is far too large to
    build before much has been learned (minutes even with no observations).
    """
    (tmp_path / "d.pddl").write_text(TOY_DOMAIN)
    (tmp_path / "p.pddl").write_text(TOY_PROBLEM)
    env = PDDLEnvironment(tmp_path / "d.pddl", tmp_path / "p.pddl")
    learner = ASCALLearner(env.signature())
    # Nothing observed yet: every combination of the undecided effects of
    # flip(?x) is a separate action in M_C; the upper border keeps one guess.
    assert len(list(learner.complete_model().actions)) == 8
    assert len(list(learner.upper_border().actions)) == 1
    s0 = env.initial_state()
    learner.update([Transition(s0, GroundAction("flip", ("a",)), env.apply(s0, GroundAction("flip", ("a",))))])
    assert _domain_text(learner.complete_model()) == _domain_text(learner.ascal.complete_model())
    assert _domain_text(learner.upper_border()) == _domain_text(learner.ascal.upper_border_single())
