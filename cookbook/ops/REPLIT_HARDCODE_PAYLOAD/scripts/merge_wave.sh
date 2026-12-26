#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# merge_wave.sh — Execute one of the 5 merge waves from UNIFIED_OPERATOR_HANDOFF.md.
# OPERATOR-ONLY. Will refuse to run unless caller passes --i-am-the-operator.
#
# Usage:
#   ./merge_wave.sh --wave 1 --i-am-the-operator         # dry-run by default
#   ./merge_wave.sh --wave 1 --i-am-the-operator --execute
#
# Wave inventory (see docs/UNIFIED_OPERATOR_HANDOFF.md for canonical list):
#   1 — hygiene PRs (41)
#   2 — scorecard / security (7)
#   3 — CI wire baseline (3)
#   4 — Fly V9 fleet (9)
#   5 — tail-end (anatomy, DOI gate, thesis)

. "$(dirname "$0")/_lib.sh"
require_gh
require_jq

WAVE=""
OPERATOR=0
EXECUTE=0

while [ $# -gt 0 ]; do
  case "$1" in
    --wave) WAVE="$2"; shift 2;;
    --i-am-the-operator) OPERATOR=1; shift;;
    --execute) EXECUTE=1; shift;;
    *) err "Unknown arg: $1"; exit 2;;
  esac
done

if [ "$OPERATOR" -ne 1 ]; then
  err "Refusing to run. CTO authority does not include merging."
  err "Only Stephen P. Lutar Jr. as repo admin can run this. Pass --i-am-the-operator if that's you."
  exit 1
fi

declare -a PRS=()
case "$WAVE" in
  1)
    LABEL="hygiene"
    # Hygiene PRs were opened by the PM/GHX subagents. Use label or naming convention.
    # A live search is for review only, never an implicit merge list.
    if [ "$EXECUTE" -eq 1 ]; then
      err "Wave 1 requires an individually reviewed list. Use dry-run to inspect candidates."
      exit 1
    fi
    gh search prs 'label:hygiene OR "chore: add" in:title' --owner "$SZL_ORG" --state open --limit 1000 --json repository,number,title,url
    exit $?

    ;;
  2)
    LABEL="scorecard_security"
    PRS=(".github:37" "vsp-otel:6" "vsp-otel:7" "vsp-otel:8" "agi-forecast:6" "agi-forecast:7" "agi-forecast:8" "szl-trust:13" "szl-cookbook:12" "szl-brand:16" "lutar-lean:19")
    ;;
  3)
    LABEL="ci_wire"
    PRS=("vsp-otel:5" "agi-forecast:5" ".github:36")
    ;;
  4)
    LABEL="fly_v9_fleet"
    PRS=("ouroboros:31" "ouroboros:32" "sentra:22" "vsp-otel:4" "agi-forecast:4" "lutar-lean:18" "ouroboros-thesis:44" "szl-brand:15" ".github:35")
    ;;
  5)
    LABEL="tail_end"
    PRS=("ouroboros:28" "ouroboros-thesis:38" "szl-trust:11" "ouroboros:29" "ouroboros-thesis:39" "ouroboros-thesis:46")
    ;;
  *)
    err "Usage: merge_wave.sh --wave {1|2|3|4|5} --i-am-the-operator [--execute]"
    exit 2
    ;;
esac

hdr "Wave $WAVE: $LABEL"
log "Mode: $([ "$EXECUTE" -eq 1 ] && echo EXECUTE || echo DRY-RUN)"

failures=0
for entry in "${PRS[@]}"; do
  IFS=':' read -r repo num <<< "$entry"
  if ! info=$(gh pr view "$num" --repo "$SZL_ORG/$repo" --json title,state,isDraft,headRefOid,mergeStateStatus,reviewDecision,statusCheckRollup); then
    err "Cannot inspect $repo#$num"
    failures=$((failures+1))
    continue
  fi
  log "$repo#$num $(jq -r '.title' <<< "$info")"
  if ! jq -e '
    .state == "OPEN" and .isDraft == false and .mergeStateStatus == "CLEAN" and
    (.reviewDecision == "APPROVED" or .reviewDecision == "" or .reviewDecision == null) and
    (.headRefOid | test("^[0-9a-f]{40}$")) and
    (.statusCheckRollup | type == "array" and
      any((.conclusion // .state) == "SUCCESS") and
      all((.conclusion // .state) as $s | $s == "SUCCESS" or $s == "SKIPPED" or $s == "NEUTRAL"))
  ' <<< "$info" >/dev/null; then
    err "Ineligible or unverified: $repo#$num"
    failures=$((failures+1))
    continue
  fi
  if [ "$EXECUTE" -eq 1 ]; then
    head=$(jq -r .headRefOid <<< "$info")
    if ! gh pr merge "$num" --repo "$SZL_ORG/$repo" --squash --match-head-commit "$head"; then
      err "Failed to merge: $repo#$num"
      failures=$((failures+1))
    fi
  fi
done
[ "$failures" -eq 0 ]
