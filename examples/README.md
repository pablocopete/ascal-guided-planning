# Examples

Run from the repository root after `pip install .` (each takes seconds, except
`04`, about two minutes):

```bash
python examples/01_quickstart.py
```

| Script | Shows |
|---|---|
| `01_quickstart.py` | solve a PDDL benchmark with DMPV and DH-A\*; save the learned model |
| `02_python_simulator.py` | your own system: a delivery robot whose behaviour exists only in Python |
| `03_external_program.py` | a system in another process (`manufacturing_cell.py`), spoken to over a pipe |
| `04_reuse_learning.py` | reuse what was learned on one problem for the next ones |
| `05_custom_heuristic.py` | plug your own heuristic into DH-A\* |

Set `PYTHONHASHSEED=0` to get exactly the numbers quoted in the documentation.
