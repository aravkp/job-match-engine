#!/usr/bin/env bash
# Deploy origin/main on the server, then free the disk the build used. Run as root, from the server's checkout:
#   sudo -u ubuntu git fetch -q origin && sudo -u ubuntu git show origin/main:scripts/deploy.sh > /root/deploy.sh && bash /root/deploy.sh
# It keeps exactly one rollback: the images that were live before this deploy, tagged rollback-<commit>.
# If a build fails or the new version is not ready within 90 seconds, the old code and images go back.
set -euo pipefail

REPO_USER=${REPO_USER:-ubuntu}
SERVICES=(api worker)
IMAGE=job-match-engine

as_owner() { sudo -u "$REPO_USER" git "$@"; }
compose() { docker compose --profile prod "$@"; }

wait_ready() {
  for _ in $(seq 45); do
    curl -fsS -o /dev/null http://127.0.0.1:8000/readyz 2>/dev/null && return 0
    sleep 2
  done
  return 1
}

put_back() {
  echo "putting $old back"
  as_owner switch -q --detach "$old"
  for s in "${SERVICES[@]}"; do docker tag "$IMAGE-$s:rollback-$old" "$IMAGE-$s:latest"; done
  compose up -d --no-deps "${SERVICES[@]}" 2>&1 | tail -2
  if wait_ready; then echo "$old is live again"; else echo "$old is not ready either: check docker compose logs"; fi
  exit 1
}

[ -z "$(as_owner status --porcelain)" ] || { echo "the checkout has local changes, stopping"; exit 1; }
old=$(as_owner rev-parse --short=7 HEAD)
as_owner fetch -q --prune origin
new=$(as_owner rev-parse --short=7 origin/main)
[ "$old" != "$new" ] || { echo "$new is already deployed"; exit 0; }

for s in "${SERVICES[@]}"; do docker tag "$IMAGE-$s:latest" "$IMAGE-$s:rollback-$old"; done
as_owner switch -q main
as_owner merge -q --ff-only origin/main
echo "deploying $new over $old"

for s in "${SERVICES[@]}"; do
  compose build "$s" >/root/build.log 2>&1 || { echo "build of $s failed"; tail -15 /root/build.log; put_back; }
done
compose up -d --no-deps "${SERVICES[@]}" 2>&1 | tail -2
wait_ready || { echo "$new is not ready"; compose logs --tail 20 api 2>&1 | cut -c1-200; put_back; }
echo "$new is live"

# Only now that the new version works: drop older rollbacks and the build cache.
for s in "${SERVICES[@]}"; do
  docker images --format '{{.Repository}}:{{.Tag}}' "$IMAGE-$s" | grep ':rollback-' | grep -v ":rollback-$old\$" \
    | xargs -r docker rmi >/dev/null || true
done
docker builder prune -af 2>&1 | tail -1
df -h / | tail -1
