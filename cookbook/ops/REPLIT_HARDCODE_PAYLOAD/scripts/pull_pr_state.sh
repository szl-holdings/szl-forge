#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Refresh every configured repository once. Publish only a complete snapshot.
. "$(dirname "$0")/_lib.sh"
set -e
require_gh
require_jq

OUT="$DATA_DIR/all_open_prs.json"
tmp=$(mktemp -d "$DATA_DIR/.prs.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
# gh pr list defaults to 30 results. A full response at this ceiling is
# ambiguous, so refuse it rather than treating a truncated snapshot as complete.
limit=1000
fields=number,title,headRefName,baseRefName,isDraft,mergeable,mergeStateStatus,createdAt,updatedAt,author,labels,statusCheckRollup,url
for repo in "${SZL_REPOS[@]}"; do
  log "Fetching open PRs for $SZL_ORG/$repo ..."
  if ! gh pr list --repo "$SZL_ORG/$repo" --state open --limit "$limit" --json "$fields" > "$tmp/raw"; then
    err "PR inventory unavailable for $repo. Previous snapshot retained."
    exit 1
  fi
  jq -ces --arg repo "$repo" --argjson limit "$limit" '
    if length != 1 or (.[0]|type) != "array" then error("expected one PR array")
    elif (.[0]|length) >= $limit then error("PR inventory at limit for " + $repo)
    else .[0] | map(if (.number|type) != "number" or (.isDraft|type) != "boolean"
      then error("invalid PR row") else . + {repo:$repo} end)
    end
  ' "$tmp/raw" >> "$tmp/pages"
done
jq -es 'if length == 0 then error("empty repository list") else add end' "$tmp/pages" > "$tmp/all"
total=$(jq 'length' "$tmp/all")
mv -- "$tmp/all" "$OUT"
ok "Wrote $OUT — $total open PRs"
