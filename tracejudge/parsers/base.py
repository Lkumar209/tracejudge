"""Abstract base class for all trace parsers."""

from __future__ import annotations
import abc
from typing import Any

from tracejudge.models.trace import Trace


class BaseParser(abc.ABC):
    """Parse raw agent execution data into a canonical Trace."""

    @abc.abstractmethod
    def parse(self, data: dict[str, Any] | list[Any], trace_id: str | None = None) -> Trace:
        """Convert raw data into a Trace object."""

    @classmethod
    @abc.abstractmethod
    def can_parse(cls, data: dict[str, Any] | list[Any]) -> bool:
        """Return True if this parser can handle the given raw data."""

    def _make_trace_id(self, data: Any) -> str:
        import hashlib, json
        try:
            raw = json.dumps(data, sort_keys=True, default=str)
        except Exception:
            raw = str(data)
        return hashlib.md5(raw.encode()).hexdigest()[:12]
