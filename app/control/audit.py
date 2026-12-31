from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class AuditEvent:
    """An audit record whose serialized form is fixed at construction.

    The payload must be JSON-serializable. Serialization happens in
    __post_init__, so a bad payload fails immediately, before anything
    is written to the database.
    """

    project_id: str
    event_type: str
    actor: str
    payload: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=_utc_now)
    _serialized: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        snapshot = json.dumps(
            {
                "project_id": self.project_id,
                "event_type": self.event_type,
                "actor": self.actor,
                "payload": self.payload,
                "timestamp": self.timestamp,
            },
            sort_keys=True,
        )
        object.__setattr__(self, "_serialized", snapshot)

    def to_json(self) -> str:
        return self._serialized