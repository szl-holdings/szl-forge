#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Summarize the open PR snapshot. Drafts are reported but do not block.
. "$(dirname "$0")/_lib.sh"
set -e
require_jq

PRS="$DATA_DIR/all_open_prs.json"
[ -f "$PRS" ] || { err "Run pull_pr_state.sh first."; exit 1; }
OUT_MD="$OUT_DIR/ci_status.md"
OUT_JSON="$OUT_DIR/ci_status.json"
tmp=$(mktemp -d "$OUT_DIR/.ci.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT

# Legacy StatusContext uses state. An unfinished CheckRun may have an
# empty string for conclusion, which jq's // operator does not coalesce.
jq -es '
  def rollup:
    if . == null or . == [] then "NONE"
    elif type != "array" then error("malformed statusCheckRollup")
    else
      map(if (.conclusion // "") != "" then .conclusion
          else .state // .status // "UNKNOWN" end)
      | if any(.=="FAILURE" or .=="ERROR") then "FAIL"
        elif any(.=="CANCELLED") then "CANCELLED"
        elif any(.=="ACTION_REQUIRED") then "ACTION_REQ"
        elif any(.=="TIMED_OUT") then "TIMEOUT"
        elif any(.=="PENDING" or .=="IN_PROGRESS" or .=="QUEUED" or .=="WAITING" or .=="REQUESTED") then "PENDING"
        elif all(.=="SUCCESS" or .=="NEUTRAL" or .=="SKIPPED") then
          if any(.=="SUCCESS") then "PASS" else "NONE" end
        else "MIXED" end
    end;
  if length != 1 or (.[0]|type) != "array" then error("expected one PR array") else .[0] end
  | map(if (.isDraft|type) != "boolean" then error("missing draft status") else
      {repo, number, title, isDraft, mergeStateStatus, ci_rollup: (.statusCheckRollup|rollup)}
    end)
' "$PRS" > "$tmp/rollup.json"

{
  echo "# CI Status — Open PRs"
  echo
  echo "Generated: $(date -u +%FT%TZ)"
  echo
  echo "| Repo | PR | Title | Draft | Mergeable | CI |"
  echo "|------|----|-------|-------|-----------|-----|"
  jq -r '.[] | [.repo, ("#" + (.number|tostring)), .title, .isDraft, (.mergeStateStatus // "?"), .ci_rollup]
    | map(tostring | split("|") | join("\\|") | gsub("[\\r\\n]"; " "))
    | "| " + join(" | ") + " |"' "$tmp/rollup.json"
} > "$tmp/rollup.md"

blocking=$(jq '[.[] | select(.isDraft == false and .ci_rollup != "PASS")] | length' "$tmp/rollup.json")
mv -- "$tmp/rollup.json" "$OUT_JSON"
mv -- "$tmp/rollup.md" "$OUT_MD"
log "Non-draft PRs without confirmed passing CI: $blocking. Report: $OUT_MD"
[ "$blocking" -eq 0 ]
