"""The command line (ascal_guided_planning.cli)."""

import json

import pytest

import toy
from ascal_guided_planning.algorithms import DMPVConfig
from ascal_guided_planning.cli import _parse_overrides, main


def test_options(capsys):
    assert main(["options", "dmpv"]) == 0
    out = capsys.readouterr().out
    assert "tiers = ('sound', 'border', 'complete') / ('border', 'complete')" in out
    assert "Models to plan in" in out
    assert main(["options", "dh-astar"]) == 0
    assert "heuristic = 'hff' / 'lmcut'" in capsys.readouterr().out


def test_solve_writes_plan_model_and_json(tmp_path, capsys):
    domain, problem = toy.pddl_files(tmp_path)
    plan, model, log = tmp_path / "plan.txt", tmp_path / "m.pddl", tmp_path / "run.log"
    rc = main(["solve", str(domain), str(problem), "-a", "dh-astar", "-p", "optimal",
               "--json", "--plan-out", str(plan), "--model-out", str(model), "--log", str(log)])
    assert rc == 0
    result = json.loads(capsys.readouterr().out)
    assert result["solved"] and result["optimal"]
    assert plan.read_text().splitlines() == result["plan"]
    assert "(:action pick" in model.read_text() and "[model_guided]" in log.read_text()


def test_exit_codes(tmp_path, capsys):
    domain, problem = toy.pddl_files(tmp_path)
    assert main(["solve", str(domain), str(problem), "--set", "bogus=1"]) == 2
    assert main(["solve", str(domain), str(problem), "--set", "tiers=sound,nope"]) == 2
    assert main(["solve", str(domain), str(problem), "-a", "dh-astar",
                 "--set", "max_iterations=1"]) == 1
    assert main(["solve", str(tmp_path / "missing.pddl"), str(problem)]) == 2
    assert main([]) == 2


def test_parse_overrides():
    got = _parse_overrides(["tiers=sound,border", "post_run_checks=false", "border_cap=4",
                            "planner=lama", "certify_time_limit=none", "max-iterations=7"],
                           DMPVConfig)
    assert got == {"tiers": ("sound", "border"), "post_run_checks": False, "border_cap": 4,
                   "planner": "lama", "certify_time_limit": None, "max_iterations": 7}
    with pytest.raises(ValueError):
        _parse_overrides(["experimental=1"], DMPVConfig)
