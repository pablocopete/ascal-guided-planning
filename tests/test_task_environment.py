from ascal_guided_planning import Atom, GroundAction, PDDLEnvironment, TaskSignature
from ascal_guided_planning.environment import StateCodec

from conftest import benchmark_files, random_probes


def test_atom_parse_roundtrip():
    assert Atom.parse("on(a, b)") == Atom("on", ("a", "b"))
    assert Atom.parse("on a b") == Atom("on", ("a", "b"))
    assert Atom.parse("arm_empty") == Atom("arm_empty")
    assert str(Atom("on", ("a", "b"))) == "on(a, b)"


def test_signature_has_no_dynamics(domain):
    env = PDDLEnvironment(*benchmark_files(domain))
    task = env.signature()
    assert all(not a.preconditions and not a.effects for a in task.problem.actions)
    assert task.action_names == [a.name for a in env.ground_truth.actions]
    # static fluents equal what the AAAI-27 code read from the ground truth
    assert task.static_fluents == {f.name for f in env.ground_truth.get_static_fluents()}
    assert task.initial_state == env.initial_state()


def test_header_only_domain_has_no_inferred_static_fluents(domain):
    env = PDDLEnvironment(*benchmark_files(domain))
    header = TaskSignature.from_up_problem(env.signature().problem)
    assert header.static_fluents == frozenset()


def test_state_codec_roundtrip(domain):
    env = PDDLEnvironment(*benchmark_files(domain))
    codec = StateCodec(env.signature())
    for probe in random_probes(env, 30, seed=1):
        for up_state in (probe[0], probe[3]):
            if up_state is not None:
                atoms = codec.to_atoms(up_state)
                assert codec.to_atoms(codec.to_up(atoms)) == atoms


def test_atom_api_matches_up_api(domain):
    env = PDDLEnvironment(*benchmark_files(domain))
    codec = StateCodec(env.signature())
    for pre, name, params, post, _ in random_probes(env, 40, seed=2):
        action = GroundAction(name, tuple(str(p) for p in params))
        result = env.apply(codec.to_atoms(pre), action)
        assert result == (None if post is None else codec.to_atoms(post))
        assert env.is_goal(codec.to_atoms(pre)) == env.up_is_goal(pre)
