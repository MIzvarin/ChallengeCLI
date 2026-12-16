#!/bin/bash
# Run as root after deploying migration 0002 and the Grafana provisioning tree.
set -euo pipefail
cd /opt/fitagent
umask 077
export IMAGE
IMAGE=$(cat current)
if [[ ! -e grafana.env ]]; then
    {
        printf 'GF_SECURITY_ADMIN_PASSWORD=%s\n' "$(openssl rand -hex 32)"
        printf 'GRAFANA_DB_PASSWORD=%s\n' "$(openssl rand -hex 32)"
    } > grafana.env
fi
chmod 600 grafana.env
source grafana.env
[[ $GRAFANA_DB_PASSWORD =~ ^[0-9a-f]{64}$ && -n $GF_SECURITY_ADMIN_PASSWORD ]]
# psql hashes the password locally before issuing ALTER ROLE.
printf '%s\n%s\n' "$GRAFANA_DB_PASSWORD" "$GRAFANA_DB_PASSWORD" |
    docker compose exec -T db psql -U fitagent -v ON_ERROR_STOP=1 -c '\password fitagent_monitor'
docker compose up -d --no-deps grafana
curl -fsS --retry 75 --max-time 5 --retry-delay 2 --retry-connrefused --retry-all-errors \
    http://127.0.0.1:3000/api/health
