"""
Agent Session object tracking stateful trajectories, token history, and tool interruption context.
"""

from typing import Optional, Any
from enum import Enum
import time
import uuid


class SessionStatus(str, Enum):
    ACTIVE = "ACTIVE"
    TOOL_PAUSED = "TOOL_PAUSED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class PriorityClass(str, Enum):
    LOW = "LOW"
    NORMAL = "NORMAL"
    HIGH = "HIGH"
    REALTIME = "REALTIME"


class AgentSession:
    """
    Stateful trajectory container for multi-round agent execution.
    Maintains system prompt, conversation history, token ID index, tool execution state,
    and replica affinity bindings.
    """

    def __init__(
        self,
        session_id: Optional[str] = None,
        system_prompt: str = "",
        priority_class: PriorityClass = PriorityClass.NORMAL,
        metadata: Optional[dict[str, Any]] = None
    ) -> None:
        self.session_id: str = session_id or f"session_{uuid.uuid4().hex[:10]}"
        self.system_prompt: str = system_prompt
        self.history: list[dict[str, Any]] = []
        self.token_history: list[int] = []
        
        self.cached_block_ids: list[int] = []
        self.bound_replica_id: Optional[str] = None
        
        self.status: SessionStatus = SessionStatus.ACTIVE
        self.pending_tool_call: Optional[dict[str, Any]] = None
        self.priority_class: PriorityClass = priority_class
        
        self.turns_count: int = 0
        self.created_at: float = time.time()
        self.updated_at: float = time.time()
        self.metadata: dict[str, Any] = metadata or {}

    def append_message(self, role: str, content: str, tokens: Optional[list[int]] = None) -> None:
        """Append message turn to history and update token index."""
        self.history.append({"role": role, "content": content})
        if tokens:
            self.token_history.extend(tokens)
        self.updated_at = time.time()

    def set_tool_paused(
        self,
        tool_name: str,
        tool_args: dict[str, Any],
        call_id: Optional[str] = None,
        est_duration_sec: float = 1.0
    ) -> None:
        """Transition session state to TOOL_PAUSED with registered tool invocation."""
        self.status = SessionStatus.TOOL_PAUSED
        self.pending_tool_call = {
            "call_id": call_id or f"call_{uuid.uuid4().hex[:8]}",
            "tool_name": tool_name,
            "arguments": tool_args,
            "paused_at": time.time(),
            "est_duration_sec": est_duration_sec,
        }
        self.updated_at = time.time()

    def resume_from_tool(self, tool_result: str, result_tokens: Optional[list[int]] = None) -> None:
        """Resume session state from TOOL_PAUSED after tool completion."""
        if self.pending_tool_call:
            call_info = self.pending_tool_call
            self.append_message(
                role="tool",
                content=f"[Tool '{call_info['tool_name']}' Output]: {tool_result}",
                tokens=result_tokens
            )
            self.pending_tool_call = None
        self.status = SessionStatus.ACTIVE
        self.turns_count += 1
        self.updated_at = time.time()

    def get_formatted_prompt(self) -> str:
        """Return the formatted conversation history string for text-based backends."""
        lines = []
        if self.system_prompt:
            lines.append(f"<|im_start|>system\n{self.system_prompt}<|im_end|>")
        for msg in self.history:
            if msg.get("role") == "system":
                continue
            lines.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>")
        lines.append("<|im_start|>assistant\n")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"AgentSession(id='{self.session_id}', status={self.status.value}, "
            f"turns={self.turns_count}, tokens={len(self.token_history)}, priority={self.priority_class.value})"
        )
