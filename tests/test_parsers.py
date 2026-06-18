"""Tests for the trace parser system."""

import pytest
from tracejudge.models.trace import Trace, StepType
from tracejudge.parsers.custom import CustomParser
from tracejudge.parsers.langchain import LangChainParser
from tracejudge.parsers.autogen import AutoGenParser
from tracejudge.parsers.openai import OpenAIParser
from tracejudge.parsers.registry import ParserRegistry, auto_detect_and_parse


class TestCustomParser:
    def test_can_parse_dict(self, raw_custom_trace_dict):
        assert CustomParser.can_parse(raw_custom_trace_dict) is True

    def test_cannot_parse_empty(self):
        assert CustomParser.can_parse({}) is False

    def test_parse_basic(self, raw_custom_trace_dict):
        parser = CustomParser()
        trace = parser.parse(raw_custom_trace_dict)
        assert isinstance(trace, Trace)
        assert trace.trace_id == "custom-fixture-001"
        assert trace.task == "Test task"
        assert trace.num_steps == 2
        assert trace.source_format == "custom"

    def test_parse_step_types(self, raw_custom_trace_dict):
        parser = CustomParser()
        trace = parser.parse(raw_custom_trace_dict)
        assert trace.steps[0].step_type == StepType.REASONING
        assert trace.steps[1].step_type == StepType.LLM_RESPONSE

    def test_override_trace_id(self, raw_custom_trace_dict):
        parser = CustomParser()
        trace = parser.parse(raw_custom_trace_dict, trace_id="override-id")
        assert trace.trace_id == "override-id"


class TestLangChainParser:
    def test_can_parse(self, raw_langchain_dict):
        assert LangChainParser.can_parse(raw_langchain_dict) is True

    def test_cannot_parse_custom(self, raw_custom_trace_dict):
        assert LangChainParser.can_parse(raw_custom_trace_dict) is False

    def test_parse_intermediate_steps(self, raw_langchain_dict):
        parser = LangChainParser()
        trace = parser.parse(raw_langchain_dict)
        assert isinstance(trace, Trace)
        assert trace.source_format == "langchain"
        assert trace.task == "What is 2+2?"
        tool_steps = [s for s in trace.steps if s.step_type == StepType.TOOL_CALL]
        assert len(tool_steps) == 1
        assert tool_steps[0].tool_call.name == "calculator"

    def test_parse_final_output(self, raw_langchain_dict):
        parser = LangChainParser()
        trace = parser.parse(raw_langchain_dict)
        final_steps = [s for s in trace.steps if s.step_type == StepType.LLM_RESPONSE]
        assert any("4" in s.content for s in final_steps)


class TestAutoGenParser:
    def test_can_parse(self, raw_autogen_messages):
        assert AutoGenParser.can_parse(raw_autogen_messages) is True

    def test_parse_messages(self, raw_autogen_messages):
        parser = AutoGenParser()
        trace = parser.parse(raw_autogen_messages)
        assert isinstance(trace, Trace)
        assert trace.source_format == "autogen"
        assert "AI news" in trace.task or "Summarize" in trace.task

    def test_parse_tool_calls(self, raw_autogen_messages):
        parser = AutoGenParser()
        trace = parser.parse(raw_autogen_messages)
        tc_steps = [s for s in trace.steps if s.step_type == StepType.TOOL_CALL]
        assert len(tc_steps) >= 1
        assert tc_steps[0].tool_call.name == "search_news"

    def test_parse_tool_results(self, raw_autogen_messages):
        parser = AutoGenParser()
        trace = parser.parse(raw_autogen_messages)
        tr_steps = [s for s in trace.steps if s.step_type == StepType.TOOL_RESULT]
        assert len(tr_steps) >= 1


class TestOpenAIParser:
    def test_can_parse_message_list(self):
        msgs = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
        ]
        assert OpenAIParser.can_parse(msgs) is True

    def test_cannot_parse_custom(self, raw_custom_trace_dict):
        assert OpenAIParser.can_parse(raw_custom_trace_dict) is False

    def test_parse_chat_messages(self):
        msgs = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is the weather?"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "tc1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "NYC"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "tc1", "content": "Sunny, 22°C"},
            {"role": "assistant", "content": "The weather in NYC is sunny and 22°C."},
        ]
        parser = OpenAIParser()
        trace = parser.parse(msgs)
        assert trace.source_format == "openai"
        system_steps = [s for s in trace.steps if s.step_type == StepType.SYSTEM_MESSAGE]
        assert len(system_steps) == 1
        tc_steps = [s for s in trace.steps if s.step_type == StepType.TOOL_CALL]
        assert len(tc_steps) == 1
        assert tc_steps[0].tool_call.name == "get_weather"


class TestParserRegistry:
    def test_get_known_format(self):
        parser = ParserRegistry.get("langchain")
        assert isinstance(parser, LangChainParser)

    def test_get_unknown_format_raises(self):
        with pytest.raises(ValueError, match="Unknown format"):
            ParserRegistry.get("nonexistent")

    def test_available_formats(self):
        formats = ParserRegistry.available_formats()
        assert "langchain" in formats
        assert "autogen" in formats
        assert "openai" in formats
        assert "custom" in formats

    def test_auto_detect_langchain(self, raw_langchain_dict):
        parser = ParserRegistry.auto_detect(raw_langchain_dict)
        assert isinstance(parser, LangChainParser)

    def test_auto_detect_custom(self, raw_custom_trace_dict):
        parser = ParserRegistry.auto_detect(raw_custom_trace_dict)
        assert isinstance(parser, CustomParser)


class TestAutoDetectAndParse:
    def test_auto_detect_custom(self, raw_custom_trace_dict):
        trace = auto_detect_and_parse(raw_custom_trace_dict)
        assert trace.trace_id == "custom-fixture-001"

    def test_forced_format(self, raw_custom_trace_dict):
        trace = auto_detect_and_parse(raw_custom_trace_dict, format_hint="custom")
        assert isinstance(trace, Trace)

    def test_auto_detect_langchain(self, raw_langchain_dict):
        trace = auto_detect_and_parse(raw_langchain_dict)
        assert trace.source_format == "langchain"
