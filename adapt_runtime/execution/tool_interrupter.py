"""
Tool Interrupter for stream interception, tool call parsing, and asynchronous lifecycle pause management.
"""

import json
import re
from typing import Optional, Any
from pydantic import BaseModel, Field


class ToolCallEvent(BaseModel):
    """Event emitted when a generation step initiates an external tool invocation."""

    call_id: str = Field(description="Unique call identifier for tool tracking")
    tool_name: str = Field(description="Name of the tool being executed")
    tool_args: dict[str, Any] = Field(default_factory=dict, description="Parsed arguments for the tool")
    raw_text: str = Field(description="Raw text block that triggered the tool call")
    est_duration_sec: float = Field(default=1.0, description="Estimated completion time for prefetching")


class ToolInterrupter:
    """
    Parses generation streams and text completions to detect tool call intentions,
    interrupt model decoding, and estimate tool return latency for KV-cache prefetching.
    """

    DEFAULT_LATENCY_MAP: dict[str, float] = {
        "web_search": 2.5,
        "search": 2.0,
        "code_interpreter": 1.8,
        "python_exec": 1.5,
        "database_query": 0.8,
        "sql_query": 0.8,
        "calculator": 0.1,
        "api_call": 1.2,
    }

    def __init__(self, custom_latency_map: Optional[dict[str, float]] = None) -> None:
        self.latency_map: dict[str, float] = dict(self.DEFAULT_LATENCY_MAP)
        if custom_latency_map:
            self.latency_map.update(custom_latency_map)

        # Regex patterns
        self.xml_pattern = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL | re.IGNORECASE)
        self.json_pattern = re.compile(r"\{\s*\"tool\"\s*:\s*\"([^\"]+)\"\s*,\s*\"args\"\s*:\s*(\{.*?\})\s*\}", re.DOTALL)
        self.fn_pattern = re.compile(r"Action:\s*([a-zA-Z0-9_]+)\s*\nAction Input:\s*(.*)", re.DOTALL)

    def estimate_tool_duration(self, tool_name: str) -> float:
        """Estimate execution latency in seconds for a given tool name."""
        clean_name = tool_name.strip().lower()
        for key, est in self.latency_map.items():
            if key in clean_name:
                return est
        return 1.0  # default 1.0 second fallback

    def parse_tool_call(self, text: str) -> Optional[ToolCallEvent]:
        """
        Scan output text for tool invocation syntax.

        Returns:
            ToolCallEvent if a tool call is detected, else None.
        """
        # 1. XML pattern match: <tool_call>...</tool_call>
        xml_match = self.xml_pattern.search(text)
        if xml_match:
            raw_body = xml_match.group(1).strip()
            try:
                data = json.loads(raw_body)
                tool_name = data.get("name") or data.get("tool") or "unknown_tool"
                args = data.get("parameters") or data.get("args") or {}
                est_dur = self.estimate_tool_duration(tool_name)
                return ToolCallEvent(
                    call_id=f"call_xml_{hash(text) & 0xffffff}",
                    tool_name=tool_name,
                    tool_args=args,
                    raw_text=xml_match.group(0),
                    est_duration_sec=est_dur
                )
            except json.JSONDecodeError:
                pass

        # 2. JSON pattern match: {"tool": "search", "args": {...}}
        json_match = self.json_pattern.search(text)
        if json_match:
            tool_name = json_match.group(1).strip()
            raw_args = json_match.group(2).strip()
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                args = {"raw": raw_args}

            est_dur = self.estimate_tool_duration(tool_name)
            return ToolCallEvent(
                call_id=f"call_json_{hash(text) & 0xffffff}",
                tool_name=tool_name,
                tool_args=args,
                raw_text=json_match.group(0),
                est_duration_sec=est_dur
            )

        # 3. Action / Action Input pattern match (ReAct style)
        fn_match = self.fn_pattern.search(text)
        if fn_match:
            tool_name = fn_match.group(1).strip()
            raw_input = fn_match.group(2).strip()
            try:
                args = json.loads(raw_input)
            except json.JSONDecodeError:
                args = {"input": raw_input}

            est_dur = self.estimate_tool_duration(tool_name)
            return ToolCallEvent(
                call_id=f"call_react_{hash(text) & 0xffffff}",
                tool_name=tool_name,
                tool_args=args,
                raw_text=fn_match.group(0),
                est_duration_sec=est_dur
            )

        return None
