"""Tests for scripts/backup.sh and scripts/restore.sh (no secrets, encryption, round-trip)."""

from __future__ import annotations

import os
import re
import shutil
import socket
import stat
import subprocess
import uuid
from collections.abc import Mapping
from pathlib import Path

import psycopg
import pytest

from jobmatch.config import load_fx, load_limits
from jobmatch.db.pool import create_pool
from jobmatch.ingest.seed import DeterministicFakeEncoder, seed_dev_database
from jobmatch.search.service import search
from tests.conftest import (
    _create_database,
    _drop_database,
    run_alembic_upgrade,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKUP_SCRIPT = PROJECT_ROOT / "scripts" / "backup.sh"
RESTORE_SCRIPT = PROJECT_ROOT / "scripts" / "restore.sh"


def _run_cmd(args: list[str], *, env: Mapping[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    # Only fixed repository script paths and discovered tool binaries are passed (shell=False).
    return subprocess.run(args, env=env, capture_output=True, text=True, check=False)  # noqa: S603


def _find_pg_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    candidate = Path("/Applications/Postgres.app/Contents/Versions/latest/bin") / name
    if candidate.is_file():
        return str(candidate)
    return None


def _tool_major_version(binary: str) -> int | None:
    proc = _run_cmd([binary, "--version"])
    if proc.returncode != 0:
        return None
    match = re.search(r"(\d+)(?:\.\d+)?", proc.stdout)
    return int(match.group(1)) if match else None


def _server_major_version(database_url: str) -> int:
    with psycopg.connect(database_url) as conn:
        row = conn.execute("SHOW server_version_num").fetchone()
        assert row is not None
        return int(row[0]) // 10000


def test_backup_and_restore_scripts_exist_executable_and_have_no_secrets() -> None:
    bash_bin = shutil.which("bash") or "/bin/bash"
    for script in (BACKUP_SCRIPT, RESTORE_SCRIPT):
        assert script.is_file(), f"Missing {script}"
        mode = script.stat().st_mode
        assert mode & stat.S_IXUSR, f"{script} must be executable"

        syntax = _run_cmd([bash_bin, "-n", str(script)])
        assert syntax.returncode == 0, syntax.stderr

        content = script.read_text(encoding="utf-8")
        assert "postgresql://" not in content
        assert "postgres://" not in content
        assert "AKIA" not in content
        assert "BEGIN PRIVATE KEY" not in content
        assert "BEGIN RSA PRIVATE KEY" not in content
        assert "BACKUP_ENCRYPTION_KEY=" not in content
        assert "AWS_SECRET_ACCESS_KEY=" not in content


def test_backup_and_restore_require_env_vars(tmp_path: Path) -> None:
    clean_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}

    res_backup = _run_cmd([str(BACKUP_SCRIPT)], env=clean_env)
    assert res_backup.returncode != 0
    assert "DATABASE_URL" in res_backup.stderr

    res_restore = _run_cmd(
        [str(RESTORE_SCRIPT)],
        env={**clean_env, "BACKUP_STORAGE_URI": str(tmp_path)},
    )
    assert res_restore.returncode != 0
    assert "DATABASE_URL" in res_restore.stderr


def test_backup_and_restore_stubbed_s3_and_tamper_checks(tmp_path: Path) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    s3_store = tmp_path / "s3_store"
    s3_store.mkdir()

    # Fake pg_dump / pg_restore / aws CLI to test S3 upload/download, SHA-256 tamper detection, and wrong key.
    (fake_bin / "pg_dump").write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\nout=""\nfor a in "$@"; do\n'
        '  case "$a" in --file=*) out="${a#--file=}" ;; esac\ndone\n'
        'printf "SYNTHETIC_PGDUMP_PAYLOAD\\n" > "$out"\n',
        encoding="utf-8",
    )
    (fake_bin / "pg_restore").write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\nin="${!#}"\ngrep -q "SYNTHETIC_PGDUMP_PAYLOAD" "$in"\n',
        encoding="utf-8",
    )
    (fake_bin / "aws").write_text(
        f'#!/usr/bin/env bash\nset -euo pipefail\nSTORE="{s3_store}"\n'
        'if [[ "$1" == "s3" && "$2" == "cp" ]]; then\n'
        '  src="$3"; dst="$4"\n'
        '  if [[ "$src" == s3://* ]]; then cp "${STORE}/${src##*/}" "$dst";\n'
        '  else cp "$src" "${STORE}/${dst##*/}"; fi\n'
        'elif [[ "$1" == "s3" && "$2" == "ls" ]]; then\n'
        '  for f in "${STORE}"/*.dump.enc; do [[ -e "$f" ]] && echo "2026-12-20 00:00:00 100 ${f##*/}"; done\n'
        "fi\n",
        encoding="utf-8",
    )
    for tool in ("pg_dump", "pg_restore", "aws"):
        (fake_bin / tool).chmod(0o755)

    env = {
        "PATH": f"{fake_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}",
        "DATABASE_URL": "postgresql://user:pass@localhost:5432/src",
        "TARGET_DATABASE_URL": "postgresql://user:pass@localhost:5432/dst",
        "BACKUP_STORAGE_URI": "s3://synthetic-bucket/backups",
        "BACKUP_ENCRYPTION_KEY": "correct-horse-battery-staple",
    }

    backup_res = _run_cmd([str(BACKUP_SCRIPT)], env=env)
    assert backup_res.returncode == 0, backup_res.stderr
    uploaded_uri = backup_res.stdout.strip()
    assert uploaded_uri.startswith("s3://synthetic-bucket/backups/jobmatch-")
    assert uploaded_uri.endswith(".dump.enc")

    enc_files = list(s3_store.glob("*.dump.enc"))
    assert len(enc_files) == 1
    assert b"SYNTHETIC_PGDUMP_PAYLOAD" not in enc_files[0].read_bytes()

    # Wrong decryption key fails cleanly.
    bad_key_env = dict(env, BACKUP_ENCRYPTION_KEY="wrong-key")
    bad_key_res = _run_cmd([str(RESTORE_SCRIPT)], env=bad_key_env)
    assert bad_key_res.returncode != 0

    # Tampering with encrypted payload fails SHA-256 verification before decryption.
    original_bytes = enc_files[0].read_bytes()
    enc_files[0].write_bytes(original_bytes[:-1] + (b"\x00" if original_bytes[-1:] != b"\x00" else b"\x01"))
    tamper_res = _run_cmd([str(RESTORE_SCRIPT)], env=env)
    assert tamper_res.returncode != 0
    assert "SHA-256 mismatch" in tamper_res.stderr

    # Missing .sha256 sidecar fails by default and succeeds only with explicit opt-out.
    enc_files[0].write_bytes(original_bytes)
    sha_files = list(s3_store.glob("*.sha256"))
    assert len(sha_files) == 1
    sha_bytes = sha_files[0].read_bytes()
    sha_files[0].unlink()
    missing_sha_res = _run_cmd([str(RESTORE_SCRIPT)], env=env)
    assert missing_sha_res.returncode != 0
    assert "Missing .sha256 sidecar" in missing_sha_res.stderr

    override_sha_res = _run_cmd([str(RESTORE_SCRIPT)], env={**env, "ALLOW_MISSING_SHA256": "1"})
    assert override_sha_res.returncode == 0, override_sha_res.stderr
    assert "warning: .sha256 sidecar missing" in override_sha_res.stderr

    # Restore valid payload with sidecar succeeds via latest-object lookup.
    sha_files[0].write_bytes(sha_bytes)
    restore_res = _run_cmd([str(RESTORE_SCRIPT)], env=env)
    assert restore_res.returncode == 0, restore_res.stderr
    assert "Restored backup" in restore_res.stdout


def test_nightly_backup_encrypts_with_a_public_key_and_restore_opens_it(tmp_path: Path) -> None:
    """Fake docker and curl, real openssl: the server side holds only the certificate."""
    openssl = shutil.which("openssl")
    assert openssl is not None
    fake_bin, store = tmp_path / "bin", tmp_path / "store"
    fake_bin.mkdir()
    store.mkdir()
    payload = "SYNTHETIC_PGDUMP_PAYLOAD"
    (fake_bin / "docker").write_text(
        f'#!/usr/bin/env bash\nprintf "{payload}\\n"\nexit "${{FAKE_DUMP_EXIT:-0}}"\n', encoding="utf-8"
    )
    (fake_bin / "curl").write_text(
        f'#!/usr/bin/env bash\nset -euo pipefail\nurl="${{!#}}"\n'
        f'printf "%s\\n" "$*" >> "{tmp_path}/curl.log"\n'
        'src=""; while [ $# -gt 0 ]; do [ "$1" = -T ] && src="$2"; shift; done\n'
        f'if [ -n "$src" ]; then cp "$src" "{store}/${{url##*/}}"; exit 0; fi\n'
        'case "$url" in */security-credentials/) echo role;;\n'
        '  */role) echo \'{"AccessKeyId":"AKSYNTH","SecretAccessKey":"SKSYNTH","Token":"TKSYNTH"}\';;\n'
        "  *) echo t;; esac\n",
        encoding="utf-8",
    )
    (fake_bin / "pg_restore").write_text(f'#!/usr/bin/env bash\ngrep -q "{payload}" "${{!#}}"\n', encoding="utf-8")
    for tool in fake_bin.iterdir():
        tool.chmod(0o755)
    key, cert = tmp_path / "key.pem", tmp_path / "cert.pem"
    path = {"PATH": f"{fake_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}"}
    unlock = {**path, "BACKUP_ENCRYPTION_KEY": "correct-horse-battery-staple"}
    make_key = [openssl, "genpkey", "-algorithm", "EC", "-pkeyopt", "ec_paramgen_curve:P-256", "-aes256"]
    unlock_arg = "env:BACKUP_ENCRYPTION_KEY"
    assert _run_cmd([*make_key, "-pass", unlock_arg, "-out", str(key)], env=unlock).returncode == 0
    make_cert = [openssl, "req", "-x509", "-new", "-key", str(key), "-passin", unlock_arg, "-subj", "/CN=t"]
    assert _run_cmd([*make_cert, "-out", str(cert)], env=unlock).returncode == 0

    script = str(PROJECT_ROOT / "scripts" / "nightly_backup.sh")
    server = {**path, "BACKUP_BUCKET": "synthetic", "BACKUP_REGION": "xx-test-1", "BACKUP_CERT_FILE": str(cert)}
    too_small = _run_cmd([script], env=server)
    assert too_small.returncode != 0 and "not uploading" in too_small.stderr
    server["BACKUP_MIN_BYTES"] = "10"
    assert _run_cmd([script], env={**server, "FAKE_DUMP_EXIT": "1"}).returncode != 0
    assert list(store.iterdir()) == []  # neither a tiny nor a failed dump is uploaded

    done = _run_cmd([script], env=server)
    assert done.returncode == 0, done.stderr
    calls = (tmp_path / "curl.log").read_text(encoding="utf-8")
    assert "SKSYNTH" not in calls and "TKSYNTH" not in calls
    assert calls.count("If-None-Match: *") == 2
    (backup,) = store.glob("*.dump.cms")
    assert payload.encode() not in backup.read_bytes()

    target = {**unlock, "TARGET_DATABASE_URL": "postgresql://unused", "BACKUP_STORAGE_URI": str(store)}
    no_key = _run_cmd([str(RESTORE_SCRIPT)], env=target)
    assert no_key.returncode != 0 and "BACKUP_PRIVATE_KEY_FILE" in no_key.stderr
    target["BACKUP_PRIVATE_KEY_FILE"] = str(key)
    assert _run_cmd([str(RESTORE_SCRIPT)], env={**target, "BACKUP_ENCRYPTION_KEY": "wrong"}).returncode != 0
    # A socket as stdin and no terminal: openssl on macOS then fails to unlock the key unless stdin is replaced.
    ours, theirs = socket.socketpair()
    with ours, theirs:
        restored = subprocess.run(  # noqa: S603
            [str(RESTORE_SCRIPT)],
            env=target,
            stdin=theirs.fileno(),
            capture_output=True,
            text=True,
            check=False,
            start_new_session=True,
        )
    assert restored.returncode == 0, restored.stderr


def test_backup_and_restore_round_trip_between_databases(db_base_url: str, tmp_path: Path) -> None:
    pg_dump_bin = _find_pg_tool("pg_dump")
    pg_restore_bin = _find_pg_tool("pg_restore")
    if pg_dump_bin is None or pg_restore_bin is None:
        pytest.skip("pg_dump/pg_restore not installed in this environment")

    dump_major = _tool_major_version(pg_dump_bin)
    server_major = _server_major_version(db_base_url)
    if dump_major is None or dump_major < server_major:
        pytest.skip(f"pg_dump major ({dump_major}) < Postgres server major ({server_major})")

    suffix = f"{os.getpid()}_{uuid.uuid4().hex[:8]}"
    src_db = f"jm_bkp_src_{suffix}"
    dst_db = f"jm_bkp_dst_{suffix}"
    src_url = _create_database(db_base_url, src_db)
    dst_url = _create_database(db_base_url, dst_db)

    try:
        run_alembic_upgrade(src_url, "head")
        limits = load_limits()
        encoder = DeterministicFakeEncoder(limits.embedding)
        pool = create_pool(src_url, min_size=1, max_size=2)
        try:
            seed_res = seed_dev_database(pool, n=25, encoder=encoder, fx=load_fx())
            assert not seed_res.skipped
            with pool.connection() as conn:
                conn.execute(
                    """
                    INSERT INTO users (key_hash, consent_version, consent_at, is_adult)
                    VALUES (%s, 'v1', now(), true)
                    """,
                    (b"\xab" * 32,),
                )
                src_search = search(conn, query="python postgresql", encoder=encoder, k=5)
                src_expected_ids = [r.posting_id for r in src_search.results]
                assert len(src_expected_ids) > 0
        finally:
            pool.close(timeout=2.0)

        storage_dir = tmp_path / "object_storage"
        pgbin = str(Path(pg_dump_bin).parent)
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PGBIN": pgbin,
            "DATABASE_URL": src_url,
            "TARGET_DATABASE_URL": dst_url,
            "BACKUP_STORAGE_URI": str(storage_dir),
            "BACKUP_ENCRYPTION_KEY": "synthetic-roundtrip-passphrase",
        }

        bkp_proc = _run_cmd([str(BACKUP_SCRIPT)], env=env)
        assert bkp_proc.returncode == 0, bkp_proc.stderr
        artifact_path = Path(bkp_proc.stdout.strip())
        assert artifact_path.is_file()
        assert artifact_path.parent == storage_dir
        assert not artifact_path.read_bytes().startswith(b"PGDMP")

        rst_proc = _run_cmd([str(RESTORE_SCRIPT)], env=env)
        assert rst_proc.returncode == 0, rst_proc.stderr

        with psycopg.connect(dst_url) as conn:
            postings_count = conn.execute("SELECT count(*) FROM postings").fetchone()
            emb_count = conn.execute("SELECT count(*) FROM posting_embeddings").fetchone()
            lex_count = conn.execute("SELECT count(*) FROM lexeme_df").fetchone()
            user_count = conn.execute("SELECT count(*) FROM users WHERE key_hash = %s", (b"\xab" * 32,)).fetchone()
            assert postings_count == (25,)
            assert emb_count == (25,)
            assert lex_count is not None and lex_count[0] > 0
            assert user_count == (1,)

            dst_search = search(conn, query="python postgresql", encoder=encoder, k=5)
            assert [r.posting_id for r in dst_search.results] == src_expected_ids
    finally:
        _drop_database(db_base_url, src_db)
        _drop_database(db_base_url, dst_db)
