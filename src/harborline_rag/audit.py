"""Milestone 7 - Audit logging: one JSON line per request.

Each record contains exactly the fields listed in settings.yaml (logging.include_fields),
so a request can be reconstructed: what was asked (redacted), how it was routed, which
chunks and document versions were used, which prompt/index/release/model produced the
answer, the validator results, and the escalation outcome.

Defense in depth: the pipeline redacts input before it gets here, and this logger scrubs
free-text fields again at write time. Identifier fields (ids, timestamps, versions) are
not scrubbed, because random ids can accidentally look like phone numbers.

Fail closed: if a record cannot be written, AuditError is raised and the request fails.
For a regulated bank, an unauditable answer is worse than an error. Change this in
pipeline.py if you ever want fail-open.
"""
from __future__ import annotations

import datetime as dt
import json
import threading
from pathlib import Path
from typing import Any, Iterable, Sequence

from .pii import redact


class AuditError(RuntimeError):
    pass


_ID_FIELDS = {"request_id", "timestamp", "index_id", "prompt_version", "release_version",
              "retrieved_chunk_ids", "document_versions", "model", "stage_latency_ms"}


class AuditLogger:
    def __init__(self, log_dir: Path, include_fields: Sequence[str], entities: Iterable[str],
                 allow_phone_numbers: Iterable[str] = ()):
        self.log_dir = Path(log_dir)
        self.include_fields = list(include_fields)
        self.entities = list(entities)
        self.allow_phone_numbers = list(allow_phone_numbers)
        self._lock = threading.Lock()

    def _scrub(self, value: Any) -> Any:
        if isinstance(value, str):
            return redact(value, entities=self.entities, allow_phone_numbers=self.allow_phone_numbers).text
        if isinstance(value, (list, tuple)):
            return [self._scrub(v) for v in value]
        if isinstance(value, dict):
            return {k: self._scrub(v) for k, v in value.items()}
        return value

    def write(self, record: dict) -> Path:
        missing = [f for f in self.include_fields if f not in record]
        if missing:
            raise AuditError(f"Audit record is missing configured fields: {missing}")
        out = {f: (record[f] if f in _ID_FIELDS else self._scrub(record[f])) for f in self.include_fields}
        stamp = str(out.get("timestamp") or dt.datetime.now(dt.timezone.utc).isoformat())
        path = self.log_dir / f"audit-{stamp[:10]}.jsonl"
        try:
            line = json.dumps(out, ensure_ascii=False, default=str)
            with self._lock:
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
        except OSError as exc:
            raise AuditError(f"Could not write audit record: {exc}") from exc
        return path
