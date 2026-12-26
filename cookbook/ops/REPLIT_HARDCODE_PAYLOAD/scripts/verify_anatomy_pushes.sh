#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# verify_anatomy_pushes.sh — Confirm the four required anatomy PDFs exist on each
# repo branch where the CTO pushed it.

. "$(dirname "$0")/_lib.sh"
require_gh
require_jq

hdr "Verifying anatomy figures are present on PR branches"

# Branch list from cto_prs_opened_recent.json -> anatomy section
declare -A BRANCHES=(
  ["ouroboros#29"]="docs/anatomy/4-pdfs"
  ["ouroboros-thesis#39"]="docs/anatomy/4-pdfs"
  ["ouroboros-thesis#46"]="docs/anatomy/full-16-figure-bundle"
  ["szl-brand#15"]="feat/anatomy/full-body-v2"
)

REQUIRED_FIGURES=(
  "anatomy_brain.pdf"
  "anatomy_wires.pdf"
  "anatomy_full_body.pdf"
  "hatun_body_graph.pdf"
)

OUT="$OUT_DIR/anatomy_verify.md"
{
  echo "# Anatomy Pushes Verification"
  echo
  echo "Generated: $(date -u +%FT%TZ)"
  echo
  echo "| Repo#PR | Branch | Figures Found |"
  echo "|---------|--------|----------------|"
} > "$OUT"

FAILS=0
for key in "${!BRANCHES[@]}"; do
  repo="${key%#*}"
  pr="${key#*#}"
  # Resolve once and inspect that immutable recursive tree, including nested bundles.
  if ! head=$(gh pr view "$pr" --repo "$SZL_ORG/$repo" --json headRefOid -q .headRefOid) ||
     [[ ! "$head" =~ ^[0-9a-f]{40}$ ]] ||
     ! tree=$(gh api "/repos/$SZL_ORG/$repo/git/trees/$head?recursive=1") ||
     ! files=$(jq -ce --arg prefix "${BRANCHES[$key]}/" '
       if .truncated != false or (.tree|type) != "array" then error("incomplete tree")
       else [.tree[] | select(.type=="blob") | .path |
         select(startswith($prefix) or startswith("docs/anatomy/")) |
         split("/")[-1] | select(endswith(".pdf"))] | unique end
     ' <<< "$tree"); then
    err "Could not verify the complete tree for $key"
    printf '| %s | (unavailable) | UNKNOWN |\n' "$key" >> "$OUT"
    FAILS=$((FAILS+1))
    continue
  fi
  count=$(echo "$files" | jq 'length')
  missing=""
  for fig in "${REQUIRED_FIGURES[@]}"; do
    if ! echo "$files" | jq -e --arg f "$fig" 'index($f)' >/dev/null 2>&1; then
      missing="$missing $fig"
    fi
  done

  if [ -n "$missing" ]; then
    err "$key on $head missing:$missing"
    printf '| %s | %s | ❌ found %s; missing%s |\n' "$key" "$head" "$count" "$missing" >> "$OUT"
    FAILS=$((FAILS+1))
  else
    ok "$key on $head — $count PDFs"
    printf '| %s | %s | ✅ %s PDFs |\n' "$key" "$head" "$count" >> "$OUT"
  fi
done

log "Report: $OUT"
[ "$FAILS" -eq 0 ]
