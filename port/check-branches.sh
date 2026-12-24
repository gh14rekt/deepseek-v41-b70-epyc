#!/bin/bash
# prod is the engine. diag may differ only in checks and measurements, a host
# branch only in its own directory. A host branch must merge into both cleanly.
set -euo pipefail
cd "$(dirname "$0")/.."
prod=${PROD-prod}; diag=${DIAG-diag}; host=${HOST_BRANCH-host-morgul}
bad=0
only() {
    local branch=$1 allowed=$2 f
    git merge-base --is-ancestor "$prod" "$branch" || { echo "$branch lacks the latest $prod"; bad=1; }
    while read -r f; do
        [[ $f =~ $allowed ]] || { echo "$branch must not change $f"; bad=1; }
    done < <(git diff --name-only "$prod" "$branch")
}
only "$diag" '^(port/(boot-checks|DIAG\.md|test_[^/]*|check[^/]*)|engine/planning/dsv41-fixtures/(proof|notes)[0-9a-z]*\.inc)$'
only "$host" '^host/[a-z0-9-]+/'
for base in "$prod" "$diag"; do
    git merge-tree --write-tree "$base" "$host" >/dev/null || { echo "$host conflicts with $base"; bad=1; }
done
((bad)) || echo "branches OK"
exit "$bad"
