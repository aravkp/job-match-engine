#!/usr/bin/env bash
# Daily encrypted database backup from the server to S3. Run as root by jobmatch-backup.timer
# (scripts/install_backup_timer.sh). Restore with scripts/restore.sh; see docs/RESTORE.md.
#
# The dump is encrypted with a public certificate as it is written, so no plain dump touches the disk and
# nothing on the server can open a backup. The instance role may only add new objects.
# Settings, from /root/.jobmatch-backup.env (none is a secret):
#   BACKUP_BUCKET  BACKUP_REGION  BACKUP_CERT_FILE
set -euo pipefail
umask 077

: "${BACKUP_BUCKET:?must be set}" "${BACKUP_REGION:?must be set}" "${BACKUP_CERT_FILE:?must be set}"
MIN_BYTES=${BACKUP_MIN_BYTES:-1000000}
IMDS=http://169.254.169.254/latest
cd "$(dirname "$0")/.."

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/jobmatch-nightly.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT
NAME="jobmatch-$(date -u +%Y%m%dT%H%M%SZ).dump.cms"

docker compose exec -T db pg_dump -U jobmatch -d jobmatch --format=custom --no-owner --no-privileges \
  | openssl cms -encrypt -binary -stream -aes256 -outform DER -out "$TMP_DIR/$NAME" "$BACKUP_CERT_FILE"
SIZE="$(wc -c < "$TMP_DIR/$NAME" | tr -d ' ')"
[ "$SIZE" -ge "$MIN_BYTES" ] || { echo "backup is only $SIZE bytes, not uploading" >&2; exit 1; }
DIGEST="$(openssl dgst -sha256 -r "$TMP_DIR/$NAME" | cut -d' ' -f1)"
printf '%s  %s\n' "$DIGEST" "$NAME" > "$TMP_DIR/$NAME.sha256"

# Short-lived credentials of the instance role, passed to curl in a private file, never as arguments.
TOKEN="$(curl -sSf --retry 3 -X PUT "$IMDS/api/token" -H 'X-aws-ec2-metadata-token-ttl-seconds: 300')"
ROLE="$(curl -sSf -H "X-aws-ec2-metadata-token: $TOKEN" "$IMDS/meta-data/iam/security-credentials/")"
curl -sSf -H "X-aws-ec2-metadata-token: $TOKEN" "$IMDS/meta-data/iam/security-credentials/$ROLE" | python3 -c '
import json, sys
c = json.load(sys.stdin)
print("user = \"%s:%s\"" % (c["AccessKeyId"], c["SecretAccessKey"]))
print("header = \"x-amz-security-token: %s\"" % c["Token"])' > "$TMP_DIR/curl.cfg"

for file in "$NAME" "$NAME.sha256"; do
  curl -sSf --retry 3 -K "$TMP_DIR/curl.cfg" --aws-sigv4 "aws:amz:$BACKUP_REGION:s3" \
    -H 'x-amz-content-sha256: UNSIGNED-PAYLOAD' -H 'If-None-Match: *' \
    -T "$TMP_DIR/$file" "https://$BACKUP_BUCKET.s3.$BACKUP_REGION.amazonaws.com/nightly/$file"
done
echo "backup ok: $NAME, $SIZE bytes"
