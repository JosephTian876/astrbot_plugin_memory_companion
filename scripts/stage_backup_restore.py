"""Verify a managed snapshot and restore to a new, offline data directory only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.backup_manager import BackupError, BackupManager


def main() -> int:
    parser = argparse.ArgumentParser(description="核对备份并还原到新目录。默认仅预检。")
    parser.add_argument("--backups", required=True, type=Path, help="包含 manifest.json 的备份目录")
    parser.add_argument("--id", required=True, help="面板中的备份文件名")
    parser.add_argument("--destination", required=True, type=Path, help="独立的新目录")
    parser.add_argument("--apply", action="store_true", help="校验后创建临时副本，整组通过才写出")
    args = parser.parse_args()
    try:
        result = BackupManager(args.backups).stage_restore(
            args.id, args.destination, dry_run=not args.apply
        )
    except (BackupError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
