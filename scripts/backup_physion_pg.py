#!/usr/bin/env python3
# scripts/backup_physion_pg.py
import datetime
import glob
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zoneinfo import ZoneInfo

AEST = ZoneInfo("Australia/Brisbane")
PROJ_DIR = Path("/home/andrew/physion")
SECRETS_FILE = PROJ_DIR / "docker/postgres/.pg_secrets.env"
PASSPHRASE_FILE = PROJ_DIR / "docker/postgres/.backup_passphrase"
BACKUP_ROOT = PROJ_DIR / "backups/pg_daily"
ALERT_LOG = PROJ_DIR / "backups/backup_alerts.log"
HISTORY_LOG = PROJ_DIR / "backups/backup_history.log"


def now_aest_str() -> str:
    return datetime.datetime.now(AEST).strftime("%Y-%m-%d %H:%M:%S AEST")


def log_alert(msg: str) -> None:
    line = f"[{now_aest_str()}] BACKUP_FAILURE: {msg}"
    print(line, file=sys.stderr)
    ALERT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(ALERT_LOG, "a", encoding="utf-8") as af:
        af.write(line + "\n")


def load_kv(path: Path) -> dict:
    out = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if s and not s.startswith("#") and "=" in s:
            k, v = s.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def main() -> int:
    BACKUP_ROOT.mkdir(parents=True, exist_ok=True)
    os.chmod(BACKUP_ROOT, 0o700)

    if not SECRETS_FILE.is_file():
        log_alert(f"Missing secrets file: {SECRETS_FILE}")
        return 1
    if not PASSPHRASE_FILE.is_file():
        log_alert(f"Missing passphrase file: {PASSPHRASE_FILE}")
        return 1

    sec = load_kv(SECRETS_FILE)
    dba_user = sec["PHYSION_DBA_USER"]
    dba_pw = sec["PHYSION_DBA_PASSWORD"]
    db_name = sec["PHYSION_DB_NAME"]

    dt_now = datetime.datetime.now(AEST)
    stamp = dt_now.strftime("%Y%m%d_%H%M%S_AEST")
    tag = "weekly" if dt_now.weekday() == 6 else "daily"

    enc_file = BACKUP_ROOT / f"physion_{tag}_{stamp}.dump.gpg"
    sha_file = Path(str(enc_file) + ".sha256")

    fd, tmp_dump_str = tempfile.mkstemp(prefix=f".tmp_physion_{stamp}_", suffix=".dump", dir=str(BACKUP_ROOT))
    os.close(fd)
    tmp_dump = Path(tmp_dump_str)

    try:
        # 1. Online pg_dump -Fc inside physion_db
        with open(tmp_dump, "wb") as df_out:
            res = subprocess.run(
                [
                    "docker", "exec", "-e", f"PGPASSWORD={dba_pw}", "physion_db",
                    "pg_dump", "-h", "127.0.0.1", "-U", dba_user, "-d", db_name,
                    "--format=custom", "--compress=9", "--no-owner", "--no-acl",
                ],
                stdout=df_out,
                stderr=subprocess.PIPE,
            )
        if res.returncode != 0:
            log_alert("pg_dump failed: " + res.stderr.decode("utf-8", "replace").strip())
            return 1

        # 2. Verify archive table-of-contents via pg_restore --list
        with open(tmp_dump, "rb") as df_in:
            toc_res = subprocess.run(
                ["docker", "exec", "-i", "physion_db", "pg_restore", "--list"],
                stdin=df_in,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        if toc_res.returncode != 0:
            log_alert("pg_restore --list failed: " + toc_res.stderr.decode("utf-8", "replace").strip())
            return 1

        toc_tables = sum(
            1 for ln in toc_res.stdout.decode("utf-8", "replace").splitlines()
            if "TABLE DATA" in ln
        )
        if toc_tables < 5:
            log_alert(f"Archive integrity check failed: only {toc_tables} TABLE DATA entries found")
            return 1

        # 3. Encrypt with GPG AES-256 symmetric encryption + write SHA-256
        gpg_res = subprocess.run(
            [
                "gpg", "--batch", "--yes", "--symmetric", "--cipher-algo", "AES256",
                "--passphrase-file", str(PASSPHRASE_FILE),
                "--output", str(enc_file), str(tmp_dump),
            ],
            capture_output=True,
            text=True,
        )
        if gpg_res.returncode != 0:
            log_alert("GPG encryption failed: " + gpg_res.stderr.strip())
            return 1

        os.chmod(enc_file, 0o600)
        sha_res = subprocess.run(
            ["sha256sum", enc_file.name],
            cwd=str(BACKUP_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        sha_file.write_text(sha_res.stdout, encoding="utf-8")
        os.chmod(sha_file, 0o600)

        # 4. Retention rotation: keep 14 newest daily + 8 newest weekly dumps
        daily_files = sorted(BACKUP_ROOT.glob("physion_daily_*.dump.gpg"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old_p in daily_files[14:]:
            old_p.unlink(missing_ok=True)
            Path(str(old_p) + ".sha256").unlink(missing_ok=True)

        weekly_files = sorted(BACKUP_ROOT.glob("physion_weekly_*.dump.gpg"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old_p in weekly_files[8:]:
            old_p.unlink(missing_ok=True)
            Path(str(old_p) + ".sha256").unlink(missing_ok=True)

        # 5. Optional off-site sync via rclone if PHYSION_OFFSITE_RCLONE_DEST is configured in .env
        env_map = load_kv(PROJ_DIR / ".env") if (PROJ_DIR / ".env").is_file() else {}
        offsite_dest = env_map.get("PHYSION_OFFSITE_RCLONE_DEST", "").strip()
        offsite_status = "local_only (set PHYSION_OFFSITE_RCLONE_DEST in .env or pull via scp)"
        if offsite_dest:
            if shutil.which("rclone"):
                subprocess.run(["rclone", "copy", str(enc_file), offsite_dest, "--checksum"], check=True)
                subprocess.run(["rclone", "copy", str(sha_file), offsite_dest, "--checksum"], check=True)
                offsite_status = f"synced_to_{offsite_dest}"
            else:
                log_alert("PHYSION_OFFSITE_RCLONE_DEST is configured but rclone is not installed")

        size_kb = round(enc_file.stat().st_size / 1024.0, 1)
        ok_line = (
            f"[{now_aest_str()}] BACKUP_OK file={enc_file.name} "
            f"size={size_kb}KB toc_tables={toc_tables} offsite={offsite_status}"
        )
        print(ok_line)
        with open(HISTORY_LOG, "a", encoding="utf-8") as hf:
            hf.write(ok_line + "\n")
        return 0
    finally:
        if tmp_dump.exists():
            tmp_dump.unlink()


if __name__ == "__main__":
    sys.exit(main())
