from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path


class AuditLog:
    def __init__(self, path: Path) -> None:
        self.path = path

    def record(self, *, action: str, path: Path, status: str, detail: str = "") -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "time": datetime.now(timezone.utc).isoformat(),
            "action": action,
            "path": str(path),
            "status": status,
            "detail": detail[:500],
        }
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        descriptor, name = tempfile.mkstemp(
            dir=self.path.parent, prefix=".audit-", suffix=".tmp", text=True
        )
        temporary = Path(name)
        try:
            existing = self.path.read_text(encoding="utf-8") if self.path.exists() else ""
            with os.fdopen(descriptor, "w", encoding="utf-8") as file:
                file.write(existing)
                file.write(line)
                file.flush()
                os.fsync(file.fileno())
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)

