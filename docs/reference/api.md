# Python API

Everything below is importable from `ascal_guided_planning` unless noted.

## Running

::: ascal_guided_planning.solve

::: ascal_guided_planning.make_algorithm

::: ascal_guided_planning.DMPV
    options:
      members: [satisficing, optimal, solve]

::: ascal_guided_planning.DHAStar
    options:
      members: [optimal, satisficing, solve]

::: ascal_guided_planning.Result

## Tasks and environments

::: ascal_guided_planning.TaskSignature

::: ascal_guided_planning.Environment

::: ascal_guided_planning.PDDLEnvironment
    options:
      members: [signature, initial_state, is_goal, apply, ground_truth]

::: ascal_guided_planning.Atom

::: ascal_guided_planning.GroundAction

::: ascal_guided_planning.Transition

## Learning

::: ascal_guided_planning.ASCALLearner
    options:
      members: [update, for_task, sound_model, upper_border, complete_model, border_model, converged, version_space_size, ascal]

::: ascal_guided_planning.Learner

## Heuristics (`ascal_guided_planning.heuristics`)

::: ascal_guided_planning.heuristics.Heuristic

::: ascal_guided_planning.heuristics.goal_atoms

## Plans and models (`ascal_guided_planning.io`)

::: ascal_guided_planning.io
