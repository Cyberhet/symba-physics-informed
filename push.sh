#!/bin/bash
# Save code and results to a private GitHub repository, using the account gh is logged in to.
# Use: bash push.sh            (shows the account and asks before pushing)
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
NAME="${1:-symba-physics-informed}"
stop() { echo; echo "STOPPED: $*"; exit 1; }

command -v gh > /dev/null || stop "GitHub CLI is missing. Run: brew install gh"
ME=$(gh api user -q .login 2>/dev/null) && [ -n "$ME" ] || stop "gh is not logged in. Run: gh auth login"
ID=$(gh api user -q .id)

# The home folder is already a git repository, so this project must have its own.
[ -d .git ] || { git init -q && git symbolic-ref HEAD refs/heads/main; } || stop "git init failed"
[ "$(cd "$(git rev-parse --show-toplevel)" && pwd -P)" = "$(pwd -P)" ] || stop "git points at another folder"
URL="https://github.com/$ME/$NAME.git"
OLD=$(git config remote.origin.url 2>/dev/null)
[ -z "$OLD" ] || [ "$OLD" = "$URL" ] || stop "this project is already linked to $OLD, but gh is logged in as $ME"

for p in '.venv/' 'data/raw/*.txt' 'results/logs/' '.DS_Store' '.env*' 'backup_before_*/' '*.pid' 'in_progress/'; do
  grep -qxF -- "$p" .gitignore 2>/dev/null || printf '%s\n' "$p" >> .gitignore
done
git config user.name "$ME"
git config user.email "$ID+$ME@users.noreply.github.com"
git add -A . || stop "git add failed"

IS=new; gh repo view "$ME/$NAME" > /dev/null 2>&1 && IS=existing
[ $IS = existing ] && [ -z "$OLD" ] && stop "$ME/$NAME already exists. Use another name: bash push.sh another-name"
echo
echo "  GitHub account : $ME"
echo "  Repository     : $ME/$NAME ($IS$([ $IS = new ] && echo ', private'))"
echo "  Files to save  : $(git diff --cached --name-only | wc -l | tr -d ' ')"
echo "  Trained models : $(git ls-files '*.pt' | wc -l | tr -d ' ')"
echo
printf "Push to this account? Type y and press Enter: "
read -r A; [ "$A" = y ] || [ "$A" = Y ] || stop "nothing was pushed"

if ! git diff --cached --quiet; then git commit -q -m "Save results $(date '+%Y-%m-%d %H:%M')" || stop "commit failed"; fi
[ $IS = existing ] || gh repo create "$ME/$NAME" --private || stop "could not create the repository"
[ -n "$OLD" ] || git remote add origin "$URL"
git -c credential.helper= -c credential.helper='!gh auth git-credential' push -u origin HEAD || stop "push failed, run this again"
echo; echo "DONE: https://github.com/$ME/$NAME"
