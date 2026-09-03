"""
Unit tests for Tool Interrupter pattern parsing.
"""

import pytest
from adapt_runtime.execution.tool_interrupter import ToolInterrupter


def test_tool_interrupter_xml_parsing():
    interrupter = ToolInterrupter()
    text = (
        "I will perform a search now.\n"
        "<tool_call>{\"name\": \"web_search\", \"parameters\": {\"query\": \"adapt-runtime\"}}</tool_call>"
    )

    event = interrupter.parse_tool_call(text)
    assert event is not None
    assert event.tool_name == "web_search"
    assert event.tool_args == {"query": "adapt-runtime"}
    assert event.est_duration_sec == 2.5


def test_tool_interrupter_json_parsing():
    interrupter = ToolInterrupter()
    text = "Executing tool... {\"tool\": \"calculator\", \"args\": {\"expr\": \"2+2\"}}"

    event = interrupter.parse_tool_call(text)
    assert event is not None
    assert event.tool_name == "calculator"
    assert event.tool_args == {"expr": "2+2"}
    assert event.est_duration_sec == 0.1


def test_tool_interrupter_no_match():
    interrupter = ToolInterrupter()
    text = "Standard response text with no tool calls."
    event = interrupter.parse_tool_call(text)
    assert event is None
