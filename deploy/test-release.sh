#!/bin/bash
# Exercise the release script in isolation, including the forced-command protocol.
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
sed "s|^cd /opt/fitagent$|cd '$tmp'|" "$(dirname "$0")/release" > "$tmp/release"
cd "$tmp"
cat >docker <<'MOCK'
#!/bin/bash
set -eu
echo "${IMAGE:-} $*" >> calls
case "$1 $2" in
  'login ghcr.io') test "$(cat)" = test-login ;;
  'compose run') test "${FAIL_MIGRATION:-}" != yes ;;
esac
MOCK
printf '%s\n' '#!/bin/bash' 'test "${FAIL_HEALTH:-}" != yes' >curl
if ! command -v flock >/dev/null; then
    printf '%s\n' '#!/bin/bash' '[[ "$*" == "-w 300 9" ]] && : >&9' >flock
    chmod +x flock
fi
chmod +x docker curl
export PATH="$tmp:$PATH"
digest=sha256:$(printf 'a%.0s' {1..64})
deploy() {
    printf '%s\n%s\n%s' "$1" tester test-login | bash release
}
if deploy latest; then exit 1; fi
test ! -e calls
echo "fitagent:previous" > current
if FAIL_MIGRATION=yes deploy "$digest"; then exit 1; fi
test "$(cat current)" = fitagent:previous
if grep -q 'up .* api$' calls; then exit 1; fi
if FAIL_HEALTH=yes deploy "$digest"; then exit 1; fi
grep -q '^fitagent:previous compose up .* api$' calls
test "$(cat current)" = fitagent:previous
deploy "$digest"
test "$(cat current)" = "ghcr.io/mizvarin/challengecli@$digest"
