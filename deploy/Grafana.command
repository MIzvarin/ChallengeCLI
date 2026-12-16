#!/bin/bash
set -eu
url="http://127.0.0.1:3000/d/fitagent"
ready() {
    curl --noproxy '*' -fsS --max-time 3 http://127.0.0.1:3000/api/health 2>/dev/null | grep -Eq '"database"[[:space:]]*:[[:space:]]*"ok"'
}
if ready; then
    open "$url"
    exit 0
fi
echo 'Подключаю Grafana. Оставьте это окно открытым. Для отключения нажмите Ctrl+C.'
ssh -NT -i "$HOME/.ssh/fitagent_vps" -o BatchMode=yes -o ConnectTimeout=10 \
    -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
    -L 127.0.0.1:3000:127.0.0.1:3000 root@109.120.178.182 &
tunnel=$!
trap 'kill "$tunnel" 2>/dev/null || true' EXIT
trap 'exit 0' INT TERM
for attempt in {1..15}; do
    if ! kill -0 "$tunnel" 2>/dev/null; then
        echo 'Не удалось открыть туннель. Проверьте подключение к серверу и свободен ли порт 3000.'
        exit 1
    fi
    if ready; then
        echo "$url"
        open "$url"
        wait "$tunnel"
        exit 0
    fi
    sleep 1
done
echo 'Grafana не ответила. Проверьте соединение и повторите запуск.'
exit 1
