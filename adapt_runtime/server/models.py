"""
Pydantic API request and response schemas for adapt-runtime server.
"""

from typing import Optional, Any, Union
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: str = Field(description="Message role ('system', 'user', 'assistant', 'tool')")
    content: str = Field(description="Text message content")


class ChatCompletionRequest(BaseModel):
    model: str = Field(default="adapt-agent-v1", description="Model name identifier")
    messages: list[ChatMessage] = Field(description="Array of turn messages")
    max_tokens: Optional[int] = Field(default=512, description="Max generation tokens")
    temperature: float = Field(default=0.7, description="Sampling temperature")
    stream: bool = Field(default=False, description="Enable token streaming response")
    session_id: Optional[str] = Field(default=None, description="Optional agent session ID for stateful caching")
    priority_class: str = Field(default="NORMAL", description="Priority tier ('LOW', 'NORMAL', 'HIGH', 'REALTIME')")


class ChoiceMessage(BaseModel):
    role: str = "assistant"
    content: str


class Choice(BaseModel):
    index: int = 0
    message: ChoiceMessage
    finish_reason: str = "stop"


class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[Choice]
    usage: UsageInfo
    session_id: str
    status: str
    ttft_ms: float
    prefill_hit_ratio: float
    replica_id: str


class AgentExecuteRequest(BaseModel):
    session_id: Optional[str] = Field(default=None, description="Existing session ID or None to create a new session")
    system_prompt: Optional[str] = Field(default="", description="System prompt and tool schema definition")
    prompt: str = Field(description="User turn prompt text")
    priority_class: str = Field(default="NORMAL", description="Priority tier ('LOW', 'NORMAL', 'HIGH', 'REALTIME')")
    max_tokens: Optional[int] = Field(default=512, description="Max new generation tokens")


class ToolResumeRequest(BaseModel):
    session_id: str = Field(description="ID of the tool-paused session")
    tool_result: str = Field(description="Output string returned by the external tool")
    max_tokens: Optional[int] = Field(default=512, description="Max generation tokens for post-resume turn")
