#!/usr/bin/env bash
# Continuous deployment (owner: Mariam). Updates the Azure VM to one tested commit of `dev` and
# restarts the stack. The CD workflow runs it over SSH after CI, the image smoke test and the
# publish step have passed. The VM's authorized_keys pins the workflow's key to this script
# (command="...",restrict), so that key can do nothing else; the commit comes in as
# SSH_ORIGINAL_COMMAND. Run by hand on the VM: bash deploy.sh [commit]   (default: latest dev)
set -euo pipefail

CODE=/srv/mars/code
COMPOSE_DIR="$CODE/infra/azure"
SHA="${1:-${SSH_ORIGINAL_COMMAND:-}}"

# One deployment at a time.
exec 9>/tmp/mars-deploy.lock
flock 9

cd "$CODE"
git fetch --quiet origin dev
if [ -z "$SHA" ]; then
  SHA=$(git rev-parse origin/dev)
fi
if ! [[ "$SHA" =~ ^[0-9a-f]{40}$ ]]; then
  echo "deploy: expected a full commit id, got '$SHA'" >&2
  exit 2
fi
# Only commits that are on dev may be deployed.
if ! git merge-base --is-ancestor "$SHA" origin/dev; then
  echo "deploy: $SHA is not on origin/dev" >&2
  exit 3
fi
# A newer commit may already be live if merges came quickly; never go backwards.
CURRENT=$(git rev-parse HEAD)
if [ "$CURRENT" != "$SHA" ] && git merge-base --is-ancestor "$SHA" "$CURRENT" \
   && git merge-base --is-ancestor "$CURRENT" origin/dev; then
  echo "deploy: $CURRENT is newer than $SHA and already live; nothing to do"
  exit 0
fi

# The VM is a deploy target only: it must have no local edits.
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "deploy: local changes in $CODE; refusing to overwrite them" >&2
  git status --short >&2
  exit 4
fi

git checkout --quiet --detach "$SHA"
echo "deploy: checked out $(git log -1 --format='%h %an: %s')"

cd "$COMPOSE_DIR"
docker compose up -d --build --remove-orphans
docker image prune -f > /dev/null

# Check the live site through Caddy, the way a user reaches it.
DOMAIN=$(sed -n 's/^MARS_DOMAIN=//p' .env)
for path in /api/health /; do
  ok=""
  for _ in $(seq 1 40); do
    if curl -fsS -o /dev/null --max-time 10 "https://$DOMAIN$path"; then ok=1; break; fi
    sleep 3
  done
  if [ -z "$ok" ]; then
    echo "deploy: https://$DOMAIN$path did not answer" >&2
    docker compose ps >&2
    docker compose logs --tail 40 >&2
    exit 5
  fi
  echo "deploy: https://$DOMAIN$path OK"
done
echo "deploy: $SHA is live"
