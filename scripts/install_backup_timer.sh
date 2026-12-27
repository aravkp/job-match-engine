#!/usr/bin/env bash
# Install or update the daily backup timer on the server. Run as root from the checkout.
# Needs /root/.jobmatch-backup.env first; see "Daily backups" in docs/DEPLOY.md.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
[ -r /root/.jobmatch-backup.env ] || { echo "/root/.jobmatch-backup.env is missing" >&2; exit 1; }

cat > /etc/systemd/system/jobmatch-backup.service <<EOF
[Unit]
Description=Encrypted Job Sieve database backup
Wants=network-online.target
After=network-online.target docker.service
StartLimitIntervalSec=6h
StartLimitBurst=4

[Service]
Type=oneshot
EnvironmentFile=/root/.jobmatch-backup.env
ExecStart=$REPO_DIR/scripts/nightly_backup.sh
TimeoutStartSec=15min
Restart=on-failure
RestartSec=15min
Nice=10
EOF

# 02:30 UTC is after the daily ingest at 01:17. Persistent runs a missed backup at the next boot.
cat > /etc/systemd/system/jobmatch-backup.timer <<EOF
[Unit]
Description=Daily Job Sieve database backup

[Timer]
OnCalendar=*-*-* 02:30:00 UTC
Persistent=true

[Install]
WantedBy=timers.target
EOF

systemctl daemon-reload
systemctl enable --now jobmatch-backup.timer
systemctl list-timers jobmatch-backup.timer --no-pager
