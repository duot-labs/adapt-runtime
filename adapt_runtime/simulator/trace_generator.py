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

    def __init__(self, seed: int = 42) -> None:
        random.seed(seed)

    def generate_trace_batch(
        self,
        num_sessions: int = 10,
        turns_per_session: int = 4,
        system_prompt_length_toks: int = 2048,
        tool_delay_mean_sec: float = 1.2
    ) -> list[SyntheticSessionTrace]:
        """
        Generate a batch of synthetic session traces.
        """
        traces: list[SyntheticSessionTrace] = []

        for i in range(num_sessions):
            s_id = f"trace_sess_{i:03d}"
            base_sys = random.choice(self.SYSTEM_PROMPT_TEMPLATES)
            
            # Repeat base sys prompt to match target length
            padding = " [SCHEMA_DEF: " + ("param_name string, " * 20) + "] "
            sys_prompt = base_sys + (padding * (system_prompt_length_toks // 100))

            turns: list[SyntheticTurn] = []
            for t_idx in range(turns_per_session):
                u_prompt = random.choice(self.USER_PROMPT_TEMPLATES)
                
                # 70% of turns involve a tool pause
                has_tool = random.random() < 0.70
                t_name = random.choice(self.TOOL_NAMES) if has_tool else None
                
                # Log-normal distribution for realistic tool delay timing
                t_delay = max(0.1, random.lognormvariate(mu=0.2, sigma=0.5)) if has_tool else 0.0

                turns.append(
                    SyntheticTurn(
                        turn_index=t_idx,
                        user_prompt=u_prompt,
                        est_tool_name=t_name,
                        est_tool_delay_sec=round(t_delay, 2)
                    )
                )

            prio = random.choice(["LOW", "NORMAL", "HIGH", "REALTIME"])
            traces.append(
                SyntheticSessionTrace(
                    session_id=s_id,
                    system_prompt=sys_prompt,
                    turns=turns,
                    priority_class=prio
                )
            )

        return traces
