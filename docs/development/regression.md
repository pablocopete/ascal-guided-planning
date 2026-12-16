# Regression checks

The AAAI-27 code was turned into this library in phases. Before each phase was
accepted, the library was run against the original code on a fixed sample of
tasks with the paper's settings (`PYTHONHASHSEED=0`, 8 GiB, 4 parallel jobs),
and the outputs were compared.

| Phase | What moved | Result |
|---|---|---|
| [2](../regression/phase2_dh_astar.md) | DH-A\* | 64 of 64 tasks × 2 passes: same outcome, guarantees, cost and plan validity |
| [3](../regression/phase3_dmpv.md) | DMPV | 57 of 57 tasks: identical to the original code on every field, interactions included |
| [4](../regression/phase4_aaai27.md) | the paper's experiments on the library | every coverage and cost value of the paper reproduced on 121 tasks, read with the paper's figure scripts |
| [5](phase5.md) | API additions, command line, documentation | the same 121 tasks rerun: paper values reproduced again |

Fields that must match exactly ("hard"): solved or not, stop reason and its
guarantee (optimal, unsolvable), plan cost for the optimal presets, and plan
validity in the environment. DH-A\*'s interaction counts vary between runs of
the *original* code too (parallel suffix planning), so they are compared but not
required to match.

Each report links the scripts that produced it; they can be rerun from the
repository root (see the *Rerunning* section of each report).
