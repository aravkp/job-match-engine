#!/usr/bin/env bash
# Download, verify, decrypt, and pg_restore an encrypted backup: *.dump.enc from scripts/backup.sh, or
# *.dump.cms from scripts/nightly_backup.sh.
# Usage:
#   scripts/restore.sh [BACKUP_OBJECT_URI]
# Required env:
#   TARGET_DATABASE_URL (or DATABASE_URL)  Destination Postgres connection URL
#   BACKUP_ENCRYPTION_KEY (or BACKUP_PASSPHRASE_FILE); for *.dump.cms it unlocks the private key
#   BACKUP_PRIVATE_KEY_FILE  Password-protected private key, only for *.dump.cms
# Optional env:
#   BACKUP_OBJECT_URI   Explicit backup object URI/path (if not passed as $1)
#   BACKUP_STORAGE_URI  Folder or s3:// prefix; used to pick the latest backup when no object is given
#   RESTORE_CLEAN       Set to 1 to pass --clean --if-exists to pg_restore
#   ALLOW_MISSING_SHA256 Set to 1 to allow restoring when the .sha256 sidecar is absent
#   PGBIN               Directory containing pg_restore (fallback: Postgres.app on macOS)

set -euo pipefail
umask 077

die() {
  echo "restore.sh error: $*" >&2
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

TARGET_DB="${TARGET_DATABASE_URL:-${DATABASE_URL:-}}"
[[ -n "$TARGET_DB" ]] || die "TARGET_DATABASE_URL or DATABASE_URL must be set"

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

PG_RESTORE_BIN="$(find_pg_bin pg_restore)"
command -v openssl >/dev/null 2>&1 || die "openssl is required"

SOURCE_URI="${1:-${BACKUP_OBJECT_URI:-}}"
if [[ -z "$SOURCE_URI" ]]; then
  [[ -n "${BACKUP_STORAGE_URI:-}" ]] || die "Pass a backup object URI or set BACKUP_OBJECT_URI / BACKUP_STORAGE_URI"
  PREFIX="${BACKUP_STORAGE_URI%/}"
  if [[ "$PREFIX" == s3://* ]]; then
    command -v aws >/dev/null 2>&1 || die "aws CLI is required for s3:// BACKUP_STORAGE_URI"
    LATEST_KEY="$(aws s3 ls "${PREFIX}/" | awk '$4 ~ /\.dump\.(enc|cms)$/ {print $4}' | sort | tail -n 1)"
    [[ -n "$LATEST_KEY" ]] || die "No .dump.enc or .dump.cms backup found under ${PREFIX}/"
    SOURCE_URI="${PREFIX}/${LATEST_KEY}"
  else
    LOCAL_DIR="${PREFIX#file://}"
    [[ -d "$LOCAL_DIR" ]] || die "Backup directory does not exist: $LOCAL_DIR"
    LATEST_PATH="$(find "$LOCAL_DIR" -maxdepth 1 -type f \( -name '*.dump.enc' -o -name '*.dump.cms' \) | LC_ALL=C sort | tail -n 1)"
    [[ -n "$LATEST_PATH" ]] || die "No .dump.enc or .dump.cms backup found in $LOCAL_DIR"
    SOURCE_URI="$LATEST_PATH"
  fi
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/jobmatch-restore.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

LOCAL_ENC="${TMP_DIR}/backup.dump.enc"
LOCAL_SHA="${TMP_DIR}/backup.dump.enc.sha256"
LOCAL_DUMP="${TMP_DIR}/plain.dump"
HAS_SHA=0

if [[ "$SOURCE_URI" == s3://* ]]; then
  command -v aws >/dev/null 2>&1 || die "aws CLI is required for s3:// backup objects"
  aws s3 cp "$SOURCE_URI" "$LOCAL_ENC" --only-show-errors
  if aws s3 cp "${SOURCE_URI}.sha256" "$LOCAL_SHA" --only-show-errors >/dev/null 2>&1; then
    HAS_SHA=1
  fi
else
  LOCAL_SRC="${SOURCE_URI#file://}"
  [[ -f "$LOCAL_SRC" ]] || die "Backup file not found: $LOCAL_SRC"
  cp "$LOCAL_SRC" "$LOCAL_ENC"
  if [[ -f "${LOCAL_SRC}.sha256" ]]; then
    cp "${LOCAL_SRC}.sha256" "$LOCAL_SHA"
    HAS_SHA=1
  fi
fi

if [[ "$HAS_SHA" -eq 1 ]]; then
  EXPECTED_SHA="$(awk 'NR==1 {print $1}' "$LOCAL_SHA")"
  ACTUAL_SHA="$(sha256_file "$LOCAL_ENC")"
  [[ "$EXPECTED_SHA" == "$ACTUAL_SHA" ]] || die "SHA-256 mismatch for ${SOURCE_URI}: expected ${EXPECTED_SHA}, got ${ACTUAL_SHA}"
elif [[ "${ALLOW_MISSING_SHA256:-0}" == "1" ]]; then
  echo "restore.sh warning: .sha256 sidecar missing for ${SOURCE_URI}; proceeding because ALLOW_MISSING_SHA256=1" >&2
else
  die "Missing .sha256 sidecar for ${SOURCE_URI} (set ALLOW_MISSING_SHA256=1 to bypass integrity check)"
fi

if [[ "$SOURCE_URI" == *.dump.cms ]]; then
  [[ -r "${BACKUP_PRIVATE_KEY_FILE:-}" ]] || die "BACKUP_PRIVATE_KEY_FILE must name a readable key for a .dump.cms backup"
  openssl cms -decrypt -binary -inform DER \
    -in "$LOCAL_ENC" \
    -out "$LOCAL_DUMP" \
    -inkey "$BACKUP_PRIVATE_KEY_FILE" \
    -passin "${PASS_ARG[1]}" </dev/null  # openssl opens the terminal even with -passin; a socket stdin breaks it
else
  openssl enc -d -aes-256-cbc -pbkdf2 -iter 100000 \
    -in "$LOCAL_ENC" \
    -out "$LOCAL_DUMP" \
    "${PASS_ARG[@]}"
fi

RESTORE_ARGS=(--no-owner --no-privileges --exit-on-error)
if [[ "${RESTORE_CLEAN:-0}" == "1" ]]; then
  RESTORE_ARGS+=(--clean --if-exists)
fi

"$PG_RESTORE_BIN" "${RESTORE_ARGS[@]}" --dbname="$TARGET_DB" "$LOCAL_DUMP"
rm -f "$LOCAL_DUMP"

echo "Restored backup from ${SOURCE_URI}"
