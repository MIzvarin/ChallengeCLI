#!/bin/bash
# Run from the trusted Mac with GitHub CLI authenticated as the repository administrator.
set -euo pipefail
umask 077
gh auth status --hostname github.com
repo=MIzvarin/ChallengeCLI
host=109.120.178.182
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
ssh-keygen -q -t ed25519 -N '' -C fitagent-actions -f "$work/key"
ssh -T -o StrictHostKeyChecking=yes -o IdentitiesOnly=yes -i "$HOME/.ssh/fitagent_vps" "root@$host" \
    'set -eu
    id deploy >/dev/null
    read -r pub
    case "$pub" in ssh-ed25519\ *\ fitagent-actions) ;; *) exit 1 ;; esac
    install -d -m 755 -o root -g root /home/deploy/.ssh
    echo "restrict,command=\"sudo -n /opt/fitagent/deploy/release\" $pub" > /home/deploy/.ssh/authorized_keys
    chmod 644 /home/deploy/.ssh/authorized_keys
    cut -d" " -f1,2 /etc/ssh/ssh_host_ed25519_key.pub' < "$work/key.pub" > "$work/hostkey"
gh secret set VPS_HOST -R "$repo" -b "$host"
gh secret set VPS_PORT -R "$repo" -b 22
gh secret set VPS_USER -R "$repo" -b deploy
gh secret set VPS_KNOWN_HOSTS -R "$repo" -b "$host $(cat "$work/hostkey")"
gh secret set VPS_SSH_KEY -R "$repo" < "$work/key"
