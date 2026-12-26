#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Collect evidence for the historical audit. Missing and unimplemented
# checks stay UNKNOWN. A partial set of source probes cannot certify all IDs.
. "$(dirname "$0")/_lib.sh"
require_gh
require_jq
OUT="$OUT_DIR/phd_defects_status.md"
{
  echo "# PhD Defect Verification — $(date -u +%FT%TZ)"
  echo
  echo "| # | Defect | Check | Status |"
  echo "|---|--------|-------|--------|"
} > "$OUT" || exit 1
FAILS=0

mark() {
  printf '| %s | %s | %s | %s |\n' "$1" "$2" "$3" "$4" >> "$OUT" || exit 1
  if [[ "$4" != "✅ RESOLVED" ]]; then FAILS=$((FAILS+1)); fi
}

read_source() {
  local data
  data=$(gh api "/repos/$SZL_ORG/$1/contents/$2?ref=$3" --jq '.content' | base64 -d) || return 1
  [ -n "$data" ] || return 1
  printf '%s' "$data"
}

read_tree() {
  gh api "/repos/$SZL_ORG/$1/git/trees/main?recursive=1" |
    jq -ce 'if .truncated == false and (.tree|type)=="array"
      then [.tree[] | select(.type=="blob") | .path] else error("incomplete tree") end'
}

total=0
available=yes
for f in Lutar/Bound.lean Lutar/Uniqueness.lean; do
  if ! source=$(read_source lutar-lean "$f" main); then
    available=no
    continue
  fi
  n=$(awk '/^[[:space:]]*sorry([[:space:]]|$)/ {count++} END {print count+0}' <<< "$source") || exit 1
  total=$((total+n))
done
if [ "$available" != yes ]; then
  mark D1 "sorry count" "source unavailable" "⚠ UNKNOWN"
elif [ "$total" -eq 0 ]; then
  mark D1 "sorry count" "no matching lines in the two files" "✅ RESOLVED"
else
  mark D1 "sorry count" "$total matches" "❌ OPEN"
fi

if ! lake=$(read_source lutar-lean lakefile.lean main); then
  mark D2 "TH8 in build" "source unavailable" "⚠ UNKNOWN"
elif grep -qE 'lean_lib[[:space:]]+«?TH8»?' <<< "$lake"; then
  mark D2 "TH8 in build" "library declared" "✅ RESOLVED"
else
  mark D2 "TH8 in build" "no declaration found" "❌ OPEN"
fi

if ! linrec=$(read_source lutar-lean TH8/lean_v2/LinearReceipt.lean feat/th8/lean-v2-close-7-sorries); then
  mark D3 "Declaration check" "source unavailable" "⚠ UNKNOWN"
elif grep -qE '^[[:space:]]*axiom[[:space:]]+sha256_inj' <<< "$linrec"; then
  mark D3 "Declaration check" "declaration remains" "❌ OPEN"
else
  mark D3 "Declaration check" "declaration not found" "✅ RESOLVED"
fi

for r in vsp-otel agi-forecast; do
  if ! files=$(read_tree "$r"); then
    mark "D5/$r" "$r contents" "tree unavailable" "⚠ UNKNOWN"
    continue
  fi
  count=$(jq '[.[] | select(test("(^|/)(src/|lib/|index[.]ts$|index[.]js$)"))] | length' <<< "$files") || exit 1
  if [ "$count" -gt 0 ]; then
    mark "D5/$r" "$r contents" "$count candidate paths, validate implementation" "⚠ UNKNOWN"
  else
    mark "D5/$r" "$r contents" "no expected source paths" "❌ OPEN"
  fi
done

if ! files=$(read_tree ouroboros); then
  mark D6 "runLoop integration" "tree unavailable" "⚠ UNKNOWN"
else
  count=$(jq '[.[] | select(test("loop.*test|test.*loop"; "i"))] | length' <<< "$files") || exit 1
  mark D6 "runLoop integration" "$count candidate files, execution evidence needed" "⚠ UNKNOWN"
fi

if ! gap=$(read_source ouroboros-thesis GAP_REPORT.md main); then
  mark D9 "GAP-AXIS" "source unavailable" "⚠ UNKNOWN"
elif grep -qiE 'GAP-AXIS.*(RESOLVED|CLOSED)' <<< "$gap"; then
  mark D9 "GAP-AXIS" "report marks the entry resolved" "✅ RESOLVED"
elif grep -qiF 'GAP-AXIS' <<< "$gap"; then
  mark D9 "GAP-AXIS" "entry remains" "❌ OPEN"
else
  mark D9 "GAP-AXIS" "entry unavailable" "⚠ UNKNOWN"
fi

if ! rc=$(read_source ouroboros ouroboros-runtime-contract.v2.json main) ||
   ! jq -e 'type == "object" and length > 0' <<< "$rc" >/dev/null; then
  mark D16 "Runtime contract" "unavailable or invalid" "⚠ UNKNOWN"
elif grep -qF 'SZL Consulting LTD' <<< "$rc"; then
  mark D16 "Runtime contract" "old organization label remains" "❌ OPEN"
else
  mark D16 "Runtime contract" "old label not found in v2 contract" "✅ RESOLVED"
fi

while IFS='|' read -r id description; do
  mark "$id" "$description" "manual evidence required" "⚠ UNKNOWN"
done <<'CLAIMS'
D4|Agreement between theorem and runtime aggregation
D7|Observed dashboard telemetry
D8|Cancellation support
D10|Forecast evidence
D11|Substantive weight proof
D12|Substantive uniqueness proof
D13|Instantiation behavior
D14|Runtime implementation
D15|Benchmark disclosure
D17|Historical policy finding disposition
D18|Scorecard probe
CLAIMS

log "Defect status report: $OUT"
cat "$OUT"
[ "$FAILS" -eq 0 ]
