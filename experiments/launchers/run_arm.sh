#!/usr/bin/env bash
# Reproduce one experimental arm of the paper.
#
#   bash experiments/launchers/run_arm.sh <arm> [domain ...]
#   bash experiments/launchers/run_arm.sh --list
#
# Arm names are the labels used in the paper's figures. Each arm's flags are
# reproduced verbatim from the `# argv:` header recorded in the published logs
# under each system's results/ directory, so re-running an arm issues the same command
# line that produced the reported results (for DMPV-sat, the LAMA reruns).
#
# Environment overrides:
#   DOMAINS       space-separated domain list        (default: all 8 below)
#   JOBS          parallel instances                 (default: 4)
#   TIME_LIMIT    per-instance wall limit, seconds   (default: 3600)
#   MEM_GB        per-instance memory cap, GiB       (default: 8)
#   RESULTS_ROOT  output directory                   (default: experiments/<arm>_rerun)
#   PYTHON        interpreter                        (default: python)
#   DRY_RUN=1     print the command lines, run nothing
#
# Budget note: the paper reports 3600 s / 8 GiB per instance. Every arm applies
# the cap as RLIMIT_AS — the Python drivers via setrlimit(), the DMPV arms via
# `ulimit -v` here, because loop_ascal_cascade.py takes no memory flag. DMPV checks
# --time-limit only between iterations, so its wall limit is also enforced
# externally (`timeout -s KILL`).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BENCH="$REPO/benchmarks"

ALL_DOMAINS="blocks driverlog miconic satellite floortile gold-miner n-puzzle sokoban"
JOBS="${JOBS:-4}"
TIME_LIMIT="${TIME_LIMIT:-3600}"
MEM_GB="${MEM_GB:-8}"
PYTHON="${PYTHON:-python}"
DRY_RUN="${DRY_RUN:-0}"

usage() {
  cat <<'EOF'
usage: run_arm.sh <arm> [domain ...]

  arm             regime        planner / baseline
  --------------  ------------  ----------------------------------------------
  dh-astar-opt    optimal       DH-A*, A* over validated states, h_lmcut
  dh-astar-sat    satisficing   DH-A*, greedy (g=0), h_FF
  dmpv-opt        optimal       DMPV, tier cascade border,complete, hybrid-optimal
  dmpv-sat        satisficing   DMPV, tier cascade sound,border,complete, LAMA, first-goal
  blind           optimal       blind uniform-cost search over validated states
  olam-plus       satisficing   OLAM+ baseline  (needs its own env, see README)
  noam            satisficing   NOAM baseline   (needs its own env + clone)

All 8 domains in benchmarks/ are the domains the paper reports.
EOF
}

[[ $# -ge 1 ]] || { usage; exit 2; }
[[ "$1" == "--list" || "$1" == "-h" || "$1" == "--help" ]] && { usage; exit 0; }

ARM="$1"; shift
DOMAINS="${DOMAINS:-${*:-$ALL_DOMAINS}}"
RESULTS_ROOT="${RESULTS_ROOT:-$REPO/experiments/${ARM}_rerun}"

# Pin the interpreter hash seed for every arm, not just DMPV: set iteration
# order feeds the learner's iteration counts, so an unpinned run is not
# replayable. It must be set before the child interpreter starts, which is why
# it is exported here rather than passed as a flag. The published DH-A* and
# NOAM logs predate this pin (see README, "Runs, seeds and statistical
# treatment"); the DMPV and OLAM+ logs were produced with it.
export PYTHONHASHSEED="${PYTHONHASHSEED:-0}"

MG="$REPO/experiments/DH_ASTAR/scripts/loop_mono_weighted.py"
DMPV="$REPO/experiments/DMVP/scripts/loop_ascal_cascade.py"
BLIND="$REPO/baselines/blind/scripts/run_blind_attempt_all.py"

# --- per-instance arms ------------------------------------------------------
# Instance filenames use two different schemes across the suite
# (problem-00..19 and instance-1..20), so enumerate by glob rather than by
# constructing names. `sort -V` keeps the unpadded numbering in order.
emit_tasks() {
  local dom pddl
  for dom in $DOMAINS; do
    [[ -d "$BENCH/$dom/problems" ]] || { echo "!! no such domain: $dom" >&2; exit 1; }
    while IFS= read -r pddl; do
      printf '%s\t%s\n' "$dom" "problems/$(basename "$pddl")"
    done < <(find "$BENCH/$dom/problems" -maxdepth 1 -name '*.pddl' | sort -V)
  done
}

cmd_for() {
  local dom="$1" prob="$2"
  case "$ARM" in
    dh-astar-opt)
      printf '%q ' "$PYTHON" "$MG" --domain "$dom" --problem "$prob" \
        --domains-root "$BENCH" --results-root "$RESULTS_ROOT" \
        --heuristic lmcut --weight 1.0 --max-iterations 0 \
        --time-limit "$TIME_LIMIT" --skip-if-done --mem-limit-gb "$MEM_GB" \
        --suffix-fail-backoff 3 ;;
    dh-astar-sat)
      printf '%q ' "$PYTHON" "$MG" --domain "$dom" --problem "$prob" \
        --domains-root "$BENCH" --results-root "$RESULTS_ROOT" \
        --heuristic hff --weight 1.0 --max-iterations 0 \
        --time-limit "$TIME_LIMIT" --skip-if-done --no-prune --greedy \
        --mem-limit-gb "$MEM_GB" --suffix-fail-backoff 3 ;;
    dmpv-opt)
      # --certify-search-time-limit 900 bounds the lmcut certification search;
      # without it, LM-cut's UNSUPPORTED_PROBLEM refusal is indistinguishable
      # from a genuine UNSAT on blocks. See README, "Known deviations".
      printf '%q ' timeout -s KILL "$TIME_LIMIT" "$PYTHON" "$DMPV" --domain "$dom" --problem "$prob" \
        --benchmarks-root "$BENCH" --results-root "$RESULTS_ROOT" \
        --time-limit "$TIME_LIMIT" --border-export single --fd-mode hff \
        --fd-mode-certify lmcut --certify-search-time-limit 900 \
        --tiers border,complete --terminate-on hybrid-optimal \
        --track-version-space ;;
    dmpv-sat)
      printf '%q ' timeout -s KILL "$TIME_LIMIT" "$PYTHON" "$DMPV" --domain "$dom" --problem "$prob" \
        --benchmarks-root "$BENCH" --results-root "$RESULTS_ROOT" \
        --time-limit "$TIME_LIMIT" --border-export single --fd-mode lama-first \
        --tiers sound,border,complete --terminate-on first-goal \
        --track-version-space ;;
    blind)
      printf '%q ' "$PYTHON" "$BLIND" --domain "$dom" --problem "$prob" \
        --benchmarks-root "$BENCH" --results-root "$RESULTS_ROOT" \
        --attempt-mode count --max-expansions 0 --max-wall-sec "$TIME_LIMIT" \
        --mem-limit-gb "$MEM_GB" ;;
  esac
  printf '\n'
}

run_per_instance() {
  local n=0
  local tasks; tasks="$(emit_tasks)"
  n=$(printf '%s\n' "$tasks" | grep -c . || true)
  echo "[run_arm] arm=$ARM instances=$n jobs=$JOBS limit=${TIME_LIMIT}s/${MEM_GB}GiB"
  echo "[run_arm] results -> $RESULTS_ROOT"
  [[ "$DRY_RUN" == "1" ]] || mkdir -p "$RESULTS_ROOT"

  # DMPV takes no memory flag: apply the cap as `ulimit -v` in this shell.
  # (PYTHONHASHSEED is pinned for every arm, above.)
  if [[ "$ARM" == dmpv-* ]]; then
    ulimit -v $(( MEM_GB * 1024 * 1024 )) || echo "!! could not set ulimit -v" >&2
  fi

  local runner
  if [[ "$DRY_RUN" == "1" ]]; then runner="cat"; else runner="xargs -P $JOBS -I{} bash -c {}"; fi
  while IFS=$'\t' read -r dom prob; do
    [[ -n "$dom" ]] || continue
    cmd_for "$dom" "$prob"
  done <<< "$tasks" | $runner
}

# --- whole-suite baselines --------------------------------------------------
# OLAM+ and NOAM are batch drivers: one invocation covers the suite, and each
# needs its own environment (see README, "Baselines").
run_olam_plus() {
  local drv="$REPO/baselines/olam_plus/scripts/olam_plus.py"
  [[ -f "$drv" ]] || { echo "!! missing $drv" >&2; exit 1; }
  local probe_err
  probe_err="$("$PYTHON" -c 'import olam.OLAM' 2>&1)" || {
    echo "!! cannot import OLAM with $PYTHON:" >&2
    printf '     %s\n' "$(printf '%s\n' "$probe_err" | tail -3)" >&2
    echo "   Install it in a separate environment: pip install olam==1.0.3" >&2
    exit 1
  }
  [[ "$TIME_LIMIT" == 3600 && "$MEM_GB" == 8 ]] || \
    echo "!! olam_plus.py has the 3600 s / 8 GiB budget built in; TIME_LIMIT/MEM_GB are ignored" >&2
  local cmd=("$PYTHON" "$drv" --out "$RESULTS_ROOT" --jobs "$JOBS" --restarts 5 $DOMAINS)
  if [[ "$DRY_RUN" == "1" ]]; then printf '%q ' "${cmd[@]}"; printf '\n'; else
    mkdir -p "$RESULTS_ROOT"; "${cmd[@]}"; fi
}

run_noam() {
  local drv="$REPO/baselines/noam/scripts/run_noam_baseline.py"
  [[ -f "$drv" ]] || { echo "!! missing $drv" >&2; exit 1; }
  if [[ -z "${NOAM_ROOT:-}" ]]; then
    echo "!! NOAM_ROOT is unset. NOAM is an external dependency:" >&2
    echo "     git clone https://github.com/SPL-BGU/numeric-online-action-model-learning" >&2
    echo "     cd numeric-online-action-model-learning && git checkout 3c32db3" >&2
    echo "     export NOAM_ROOT=/path/to/that/clone" >&2
    exit 1
  fi
  local cmd=("$PYTHON" "$drv" --noam-root "$NOAM_ROOT"
    --domains-root "$BENCH" --domains $DOMAINS
    --protocol cascade-loop --time-limit "$TIME_LIMIT" --mem-limit-gb "$MEM_GB"
    --episode-steps 100 --max-outer 500 --no-post-loop-check
    --out-dir "$RESULTS_ROOT")
  if [[ "$DRY_RUN" == "1" ]]; then printf '%q ' "${cmd[@]}"; printf '\n'; else
    mkdir -p "$RESULTS_ROOT"; "${cmd[@]}"; fi
}

case "$ARM" in
  dh-astar-opt|dh-astar-sat|dmpv-opt|dmpv-sat|blind) run_per_instance ;;
  olam-plus) run_olam_plus ;;
  noam) run_noam ;;
  *) echo "!! unknown arm: $ARM" >&2; usage; exit 2 ;;
esac
