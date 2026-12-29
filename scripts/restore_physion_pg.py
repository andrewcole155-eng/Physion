#!/usr/bin/env python3
# scripts/restore_physion_pg.py
import os
import subprocess
import sys
import tempfile
from pathlib import Path

PROJ_DIR = Path("/home/andrew/physion")
SECRETS_FILE = PROJ_DIR / "docker/postgres/.pg_secrets.env"
PASSPHRASE_FILE = PROJ_DIR / "docker/postgres/.backup_passphrase"


def load_kv(path: Path) -> dict:
    out = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if s and not s.startswith("#") and "=" in s:
            k, v = s.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: restore_physion_pg.py <encrypted.dump.gpg> [target_db_name]", file=sys.stderr)
        return 1

    enc_backup = Path(sys.argv[1]).resolve()
    target_db = sys.argv[2] if len(sys.argv) >= 3 else "physion_restore_test"

    if not enc_backup.is_file():
        print(f"ERROR: Backup file not found: {enc_backup}", file=sys.stderr)
        return 1

    sha_path = Path(str(enc_backup) + ".sha256")
    if sha_path.is_file():
        subprocess.run(["sha256sum", "-c", sha_path.name], cwd=str(enc_backup.parent), check=True)

    sec = load_kv(SECRETS_FILE)
    dba_user = sec["PHYSION_DBA_USER"]
    dba_pw = sec["PHYSION_DBA_PASSWORD"]

    fd, tmp_dec_str = tempfile.mkstemp(prefix=".physion_restore_", suffix=".dump")
    os.close(fd)
    tmp_dec = Path(tmp_dec_str)

    try:
        subprocess.run(
            [
                "gpg", "--batch", "--yes", "--quiet", "--decrypt",
                "--passphrase-file", str(PASSPHRASE_FILE),
                "--output", str(tmp_dec), str(enc_backup),
            ],
            check=True,
        )

        exists = subprocess.run(
            [
                "docker", "exec", "-e", f"PGPASSWORD={dba_pw}", "physion_db",
                "psql", "-h", "127.0.0.1", "-U", dba_user, "-d", "postgres", "-tAc",
                f"SELECT 1 FROM pg_database WHERE datname='{target_db}';",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

        if exists != "1":
            subprocess.run(
                [
                    "docker", "exec", "-e", f"PGPASSWORD={dba_pw}", "physion_db",
                    "psql", "-h", "127.0.0.1", "-U", dba_user, "-d", "postgres", "-c",
                    f'CREATE DATABASE "{target_db}" OWNER "{dba_user}";',
                ],
                check=True,
            )

        with open(tmp_dec, "rb") as df_in:
            subprocess.run(
                [
                    "docker", "exec", "-i", "-e", f"PGPASSWORD={dba_pw}", "physion_db",
                    "pg_restore", "-h", "127.0.0.1", "-U", dba_user, "-d", target_db,
                    "--no-owner", "--no-acl", "--clean", "--if-exists", "--single-transaction",
                ],
                stdin=df_in,
                check=True,
            )

        row_check = subprocess.run(
            [
                "docker", "exec", "-e", f"PGPASSWORD={dba_pw}", "physion_db",
                "psql", "-h", "127.0.0.1", "-U", dba_user, "-d", target_db, "-tAc",
                "SELECT COUNT(*) FROM telemetry_records WHERE node_id='NODE-01' AND data_origin='PHYSICAL';",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

        print(f"RESTORE_VERIFIED target_db={target_db} physical_cgm_rows={row_check}")
        return 0
    finally:
        if tmp_dec.exists():
            tmp_dec.unlink()


if __name__ == "__main__":
    sys.exit(main())
