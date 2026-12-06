#!/usr/bin/env bash
# One-time setup of the MARS VM (Ubuntu 22.04 or 24.04). Run on the VM:
#   bash setup_vm.sh <dns-name> <git-branch> [data-bundle.tar.gz]
# Example:
#   bash setup_vm.sh mars-fyp.centralindia.cloudapp.azure.com mariam/integration ~/mars_data.tar.gz
# Safe to run again: it updates the code and rebuilds.
set -euo pipefail

DOMAIN="${1:?usage: setup_vm.sh <dns-name> <git-branch> [data-bundle.tar.gz]}"
BRANCH="${2:?usage: setup_vm.sh <dns-name> <git-branch> [data-bundle.tar.gz]}"
BUNDLE="${3:-}"
REPO="https://github.com/Fatima-Siddiqa/MARS.git"
CODE=/srv/mars/code

# 1. Docker
if ! command -v docker >/dev/null; then
  curl -fsSL https://get.docker.com | sudo sh
  sudo usermod -aG docker "$USER"
fi

# 2. Swap: building the frontend and loading the Forensics models needs more than 4 GB at peak
if ! swapon --show | grep -q /swapfile; then
  sudo fallocate -l 4G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
fi

# 3. Code
sudo mkdir -p /srv/mars
sudo chown "$USER" /srv/mars
if [ -d "$CODE/.git" ]; then
  git -C "$CODE" fetch origin "$BRANCH"
  git -C "$CODE" checkout -B "$BRANCH" "origin/$BRANCH"
else
  git clone --branch "$BRANCH" "$REPO" "$CODE"
fi

# 4. Data (not in git): unpack the bundle made by pack_data.ps1 into /srv/mars
if [ -n "$BUNDLE" ]; then
  tar -xzf "$BUNDLE" -C /srv/mars
fi
for d in /srv/mars/data /srv/mars/macro-data; do
  [ -d "$d" ] || { echo "Missing $d: pass the data bundle as the third argument"; exit 1; }
done

# 5. Start (sudo, because the docker group only applies after a new login)
cd "$CODE/infra/azure"
echo "MARS_DOMAIN=$DOMAIN" > .env
sudo docker compose up -d --build
sudo docker compose ps
echo
echo "MARS is starting at https://$DOMAIN (the HTTPS certificate can take a minute)."
