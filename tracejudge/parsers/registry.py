"""Parser registry with auto-detection logic."""

from __future__ import annotations
from typing import Any

from tracejudge.models.trace import Trace
from tracejudge.parsers.base import BaseParser
from tracejudge.parsers.langchain import LangChainParser
from tracejudge.parsers.autogen import AutoGenParser
from tracejudge.parsers.openai import OpenAIParser
from tracejudge.parsers.custom import CustomParser


_PARSERS: list[type[BaseParser]] = [
    LangChainParser,
    AutoGenParser,
    OpenAIParser,
    CustomParser,
]


class ParserRegistry:
    """Registry mapping format names to parser classes."""

    _registry: dict[str, type[BaseParser]] = {
        "langchain": LangChainParser,
        "autogen": AutoGenParser,
        "openai": OpenAIParser,
        "custom": CustomParser,
    }

    @classmethod
    def get(cls, format_name: str) -> BaseParser:
        key = format_name.lower()
        if key not in cls._registry:
            raise ValueError(f"Unknown format '{format_name}'. Available: {list(cls._registry)}")
        return cls._registry[key]()

    @classmethod
    def register(cls, name: str, parser_cls: type[BaseParser]) -> None:
        cls._registry[name.lower()] = parser_cls

    @classmethod
    def available_formats(cls) -> list[str]:
        return list(cls._registry.keys())

    @classmethod
    def auto_detect(cls, data: dict[str, Any] | list[Any]) -> BaseParser:
        for parser_cls in _PARSERS:
            if parser_cls.can_parse(data):
                return parser_cls()
        return CustomParser()


def auto_detect_and_parse(
    data: dict[str, Any] | list[Any],
    trace_id: str | None = None,
    format_hint: str | None = None,
) -> Trace:
    """Parse raw data into a Trace, auto-detecting format when no hint is given."""
    if format_hint:
        parser = ParserRegistry.get(format_hint)
    else:
        parser = ParserRegistry.auto_detect(data)
    return parser.parse(data, trace_id=trace_id)
