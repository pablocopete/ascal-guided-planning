# FAQ

## Why do results change between runs?

- **DMPV** is deterministic for a fixed Python hash seed. The seed changes the
  iteration order of Python sets, and that order reaches the planner's input,
  so different seeds can give different runs. Set `PYTHONHASHSEED=0` (as in the paper) before starting Python:
  `PYTHONHASHSEED=0 python my_script.py`. On blocks `problem-00`, DMPV-sat needs
  114 interactions with seed 0 and 109, 116 or 112 with other seeds; the plan
  cost is 20 every time.
- **DH-A\*** plans in the sound model in a background thread, so timing (for
  example, other programs using the CPU) affects when those plans arrive and
  the exact number of interactions. Outcome, stop reason and the optimal
  preset's plan cost are stable. With the satisficing preset the returned plan
  is the cheapest one found, so a sound-model plan that arrives earlier can
  make it cheaper: in our regression runs this happened once (blocks
  `problem-16`: cost 30 instead of 32).

## The run took longer than `time_limit`

DMPV checks the limit between iterations, so one long planner call can overrun
it. Bound planner calls with `planner_time_limit` and `certify_time_limit`.
For hard guarantees in batch experiments, run each task in its own process with
an external timeout (as `experiments/aaai27/run_arm.sh` does).

## `solved=True` but `optimal=False` with an optimal preset

The run found a working plan but stopped (time limit) before proving it optimal.
For DMPV-opt this means certification did not finish; for DH-A\*-opt, the
search had published a plan but not finished.

## Why does `interactions` differ from the number of times my `apply` was called?

Two reasons:

- By default each algorithm replays the final plan after the run to double-check
  it; DMPV also runs one sound-model plan as a diagnostic. These actions are not
  counted. Pass `post_run_checks=False` to skip them.
- `interactions` counts every action the algorithm *attempted* (the measure of
  the AAAI-27 paper). When DMPV attempts exactly the same action in exactly the
  same state as in its previous attempt, it reuses that answer instead of
  calling `apply` again (the environment is assumed deterministic). Then
  `apply` is called slightly fewer times than `interactions`: in our checks,
  once in 16 runs (4 calls for 5 interactions); DH-A\* always calls `apply`.

## `complete_model()` never returns

The full complete model has one action version for every combination of
still-undecided effects, which can be astronomically many early in learning.
Use `upper_border()` (compact) or `sound_model()` instead; see
[Learned models](guides/models.md).

## Can I use a planner other than Fast Downward?

For DMPV, yes: `planner_engine` (see [Extending](extending.md)). DH-A\*'s
sound-model suffix planner is Fast Downward; its heuristic can be any
pyperplan heuristic or your own.

## Can my system be a real robot?

Yes, if `apply` can execute an action from the state the algorithm gives it.
DMPV only needs to reset the system to its initial state between attempts; see
[Your own system](guides/your-system.md#what-the-environment-must-be-able-to-do).

## Numeric fluents, durative actions?

Not yet: the learner (ASCAL) handles classical (Boolean) planning. Numeric
planning is the planned next extension.
