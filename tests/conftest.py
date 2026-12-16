import random
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
BENCHMARKS = REPO / "benchmarks"
DOMAINS = sorted(p.name for p in BENCHMARKS.iterdir() if (p / "domain.pddl").exists())


def benchmark_files(domain: str, index: int = 0) -> tuple[Path, Path]:
    problems = sorted((BENCHMARKS / domain / "problems").glob("*.pddl"))
    return BENCHMARKS / domain / "domain.pddl", problems[index]


def random_probes(env, steps: int, seed: int = 0, negative_rate: float = 0.3):
    """Random walk in a PDDLEnvironment: UP probe tuples, mixing successes and failures."""
    rng = random.Random(seed)
    gt = env.ground_truth
    sim = env._sim
    state = env.up_initial_state()
    probes = []
    for _ in range(steps):
        applicable = list(sim.get_applicable_actions(state))
        if applicable and rng.random() > negative_rate:
            action, params = rng.choice(applicable)
        else:
            action = rng.choice(list(gt.actions))
            params = tuple(
                gt.environment.expression_manager.ObjectExp(rng.choice(list(gt.objects(p.type))))
                for p in action.parameters
            )
        probe = env.up_probe(state, action.name, params)
        probes.append(probe)
        if probe[3] is not None:
            state = probe[3]
    return probes


@pytest.fixture(params=DOMAINS)
def domain(request):
    return request.param
