#!/usr/bin/env bash
# Encrypted pg_dump backup uploaded to object storage (s3:// or local folder).
# Required env:
#   DATABASE_URL           Source Postgres connection URL (no secrets in this script)
#   BACKUP_STORAGE_URI     Destination prefix: s3://bucket/prefix, file:///path, or /local/dir
#   BACKUP_ENCRYPTION_KEY  Passphrase (or set BACKUP_PASSPHRASE_FILE to a readable file)
# Optional env:
#   PGBIN                  Directory containing pg_dump (fallback: Postgres.app on macOS)
#   BACKUP_NAME_PREFIX     Filename prefix (default: jobmatch)
#   AWS_ENDPOINT_URL       Custom S3-compatible endpoint (R2, B2, OCI Object Storage)

set -euo pipefail
umask 077

die() {
  echo "backup.sh error: $*" >&2
  exit 1
}

find_pg_bin() {
  local tool="$1"
  if [[ -n "${PGBIN:-}" && -x "${PGBIN}/${tool}" ]]; then
    echo "${PGBIN}/${tool}"
    return 0
  fi
  if command -v "$tool" >/dev/null 2>&1; then
    command -v "$tool"
    return 0
  fi
  local pgapp="/Applications/Postgres.app/Contents/Versions/latest/bin/${tool}"
  if [[ -x "$pgapp" ]]; then
    echo "$pgapp"
    return 0
  fi
  die "required binary '${tool}' not found in PATH or PGBIN"
}

sha256_file() {
  local file="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$file" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$file" | awk '{print $1}'
  else
    openssl dgst -sha256 -r "$file" | awk '{print $1}'
  fi
}

[[ -n "${DATABASE_URL:-}" ]] || die "DATABASE_URL must be set"
[[ -n "${BACKUP_STORAGE_URI:-}" ]] || die "BACKUP_STORAGE_URI must be set"

PASS_ARG=()
if [[ -n "${BACKUP_PASSPHRASE_FILE:-}" ]]; then
  [[ -r "$BACKUP_PASSPHRASE_FILE" ]] || die "BACKUP_PASSPHRASE_FILE is not readable: $BACKUP_PASSPHRASE_FILE"
  PASS_ARG=(-pass "file:${BACKUP_PASSPHRASE_FILE}")
elif [[ -n "${BACKUP_ENCRYPTION_KEY:-}" ]]; then
  export BACKUP_ENCRYPTION_KEY
  PASS_ARG=(-pass "env:BACKUP_ENCRYPTION_KEY")
else
  die "BACKUP_ENCRYPTION_KEY or BACKUP_PASSPHRASE_FILE must be set"
fi

PG_DUMP_BIN="$(find_pg_bin pg_dump)"
command -v openssl >/dev/null 2>&1 || die "openssl is required"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/jobmatch-backup.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

PREFIX="${BACKUP_NAME_PREFIX:-jobmatch}"
TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
BASE_NAME="${PREFIX}-${TIMESTAMP}-$$.dump.enc"
DUMP_FILE="${TMP_DIR}/plain.dump"
ENC_FILE="${TMP_DIR}/${BASE_NAME}"
SHA_FILE="${ENC_FILE}.sha256"

"$PG_DUMP_BIN" \
  --format=custom \
  --no-owner \
  --no-privileges \
  --file="$DUMP_FILE" \
  "$DATABASE_URL"

openssl enc -aes-256-cbc -pbkdf2 -iter 100000 -salt \
  -in "$DUMP_FILE" \
  -out "$ENC_FILE" \
  "${PASS_ARG[@]}"

rm -f "$DUMP_FILE"

DIGEST="$(sha256_file "$ENC_FILE")"
printf '%s  %s\n' "$DIGEST" "$BASE_NAME" > "$SHA_FILE"

DEST_URI="${BACKUP_STORAGE_URI%/}"
if [[ "$DEST_URI" == s3://* ]]; then
  command -v aws >/dev/null 2>&1 || die "aws CLI is required for s3:// BACKUP_STORAGE_URI"
  REMOTE_ENC="${DEST_URI}/${BASE_NAME}"
  REMOTE_SHA="${DEST_URI}/${BASE_NAME}.sha256"
  aws s3 cp "$ENC_FILE" "$REMOTE_ENC" --only-show-errors
  aws s3 cp "$SHA_FILE" "$REMOTE_SHA" --only-show-errors
  echo "$REMOTE_ENC"
else
  LOCAL_DIR="${DEST_URI#file://}"
  [[ -n "$LOCAL_DIR" ]] || die "Invalid local BACKUP_STORAGE_URI: $BACKUP_STORAGE_URI"
  mkdir -p "$LOCAL_DIR"
  cp "$ENC_FILE" "${LOCAL_DIR}/${BASE_NAME}"
  cp "$SHA_FILE" "${LOCAL_DIR}/${BASE_NAME}.sha256"
  chmod 600 "${LOCAL_DIR}/${BASE_NAME}" "${LOCAL_DIR}/${BASE_NAME}.sha256"
  echo "${LOCAL_DIR}/${BASE_NAME}"
fi
