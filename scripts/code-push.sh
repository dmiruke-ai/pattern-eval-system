#!/bin/bash
set -e

REPO=$1
shift || true

if [[ -z "$REPO" ]]; then
  echo "Usage: code-push.sh <owner/repo> [commit message]"
  exit 1
fi

# If a commit message was provided, stage all tracked changes and commit
if [[ $# -gt 0 ]]; then
  MSG="$*"
  echo "Committing: $MSG"
  git add -u
  git commit -m "$(cat <<EOF
$MSG

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
EOF
)" || echo "(nothing to commit, skipping)"
fi

echo "Unarchiving $REPO..."
gh repo unarchive "$REPO" --yes 2>/dev/null || true

echo "Pushing changes..."
git push

echo "Re-archiving $REPO..."
gh repo archive "$REPO" --yes

echo "Done."
