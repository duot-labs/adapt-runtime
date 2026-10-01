"""
Synthetic trace generator for multi-round, tool-interrupted agentic LLM workloads.
"""

import random
from typing import Optional
from pydantic import BaseModel, Field


class SyntheticTurn(BaseModel):
    turn_index: int
    user_prompt: str
    est_tool_name: Optional[str] = None
    est_tool_delay_sec: float = 0.0


class SyntheticSessionTrace(BaseModel):
    session_id: str
    system_prompt: str
    turns: list[SyntheticTurn]
    priority_class: str = "NORMAL"


class AgentTraceSimulator:
    """
    Generates synthetic benchmark traces mimicking real-world multi-round,
    tool-interrupted agentic workloads (e.g., ReAct, Plan-and-Solve, AutoGPT).
    """

    SYSTEM_PROMPT_TEMPLATES = [
        "You are an enterprise AI agent assistant with access to web search, database SQL, and python code execution tools. " * 30,
        "You are a financial analysis assistant specializing in market research and SEC 10-K filing auditing. " * 50,
        "You are a software engineering agent capable of browsing git repositories, fixing bugs, and writing unit tests. " * 40,
    ]

    USER_PROMPT_TEMPLATES = [
        "Search for the latest benchmark results on LLM prefix caching and stateful serving runtimes.",
        "Query the customer database for top spending accounts in Q3 and aggregate revenue metrics.",
        "Run a python script to simulate portfolio optimization using Monte Carlo methods.",
        "Summarize recent SEC filings for tech companies and cross-reference earnings calls.",
    ]

    TOOL_NAMES = ["web_search", "code_interpreter", "database_query", "calculator"]

    STANDARDIZED_SYSTEM_PROMPT: str = (
        "You are an enterprise autonomous agent orchestrator with multi-tool calling capabilities. "
        "Adhere strictly to tool schemas, parameter validation, and JSON action protocols. "
        "Available Tool Schemas:\n"
        "1. web_search: {'query': 'string', 'max_results': 'int', 'filter': 'string'}\n"
        "2. code_interpreter: {'language': 'python', 'code': 'string', 'timeout': 30}\n"
        "3. database_sql: {'query': 'string', 'database': 'enterprise_dw', 'limit': 100}\n"
        "4. api_executor: {'endpoint': 'string', 'method': 'POST', 'payload': 'dict'}\n"
        "Execution Protocol: Maintain state across multi-turn reasoning loops. Before invoking external tools, "
        "state execution rationale. All outputs must follow structured XML or JSON tool call formats.\n"
    )

    @classmethod
    def get_static_system_prompt(cls, target_length_toks: int = 2048) -> str:
        """Generate a deterministic, standardized system prompt and schema prefix."""
        base = cls.STANDARDIZED_SYSTEM_PROMPT
        schema_unit = (
            " [SCHEMA_DEF: param_id string, type string, required boolean, description string, "
            "validation_regex string, default_value any, permission_scope read_write] "
        )
        num_units = max(1, target_length_toks // 25)
        return base + (schema_unit * num_units)

    def __init__(self, seed: int = 42) -> None:
        random.seed(seed)

    def generate_trace_batch(
        self,
        num_sessions: int = 10,
        turns_per_session: int = 4,
        system_prompt_length_toks: int = 2048,
        tool_delay_mean_sec: float = 1.0,
        standardize_prefix: bool = True
    ) -> list[SyntheticSessionTrace]:
        """
        Generate a batch of synthetic session traces with standardized prefix support.
        """
        traces: list[SyntheticSessionTrace] = []
        static_sys_prompt = self.get_static_system_prompt(system_prompt_length_toks)

        for i in range(num_sessions):
            s_id = f"trace_sess_{i:03d}"
            if standardize_prefix:
                sys_prompt = static_sys_prompt
            else:
                base_sys = random.choice(self.SYSTEM_PROMPT_TEMPLATES)
                padding = " [SCHEMA_DEF: " + ("param_name string, " * 20) + "] "
                sys_prompt = base_sys + (padding * (system_prompt_length_toks // 100))

            turns: list[SyntheticTurn] = []
            for t_idx in range(turns_per_session):
                u_prompt = self.USER_PROMPT_TEMPLATES[t_idx % len(self.USER_PROMPT_TEMPLATES)]
                t_name = self.TOOL_NAMES[t_idx % len(self.TOOL_NAMES)]
                t_delay = max(0.2, tool_delay_mean_sec)

                turns.append(
                    SyntheticTurn(
                        turn_index=t_idx,
                        user_prompt=u_prompt,
                        est_tool_name=t_name,
                        est_tool_delay_sec=round(t_delay, 2)
                    )
                )

            prio = "HIGH" if (i % 3 == 0) else "NORMAL"
            traces.append(
                SyntheticSessionTrace(
                    session_id=s_id,
                    system_prompt=sys_prompt,
                    turns=turns,
                    priority_class=prio
                )
            )

        return traces

    @classmethod
    def load_traces_from_jsonl(
        cls,
        file_path: str,
        max_sessions: Optional[int] = None
    ) -> list[SyntheticSessionTrace]:
        """
        Load realistic session traces from a JSONL file (e.g. SWE-bench or GAIA).
        """
        import json
        traces: list[SyntheticSessionTrace] = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                data = json.loads(line)
                turns = [
                    SyntheticTurn(
                        turn_index=t.get("turn_index", idx),
                        user_prompt=t.get("user_prompt", ""),
                        est_tool_name=t.get("est_tool_name"),
                        est_tool_delay_sec=float(t.get("est_tool_delay_sec", 0.0))
                    )
                    for idx, t in enumerate(data.get("turns", []))
                ]
                traces.append(
                    SyntheticSessionTrace(
                        session_id=data.get("session_id", f"session_{len(traces)}"),
                        system_prompt=data.get("system_prompt", ""),
                        turns=turns,
                        priority_class=data.get("priority_class", "NORMAL")
                    )
                )
                if max_sessions and len(traces) >= max_sessions:
                    break
        return traces
