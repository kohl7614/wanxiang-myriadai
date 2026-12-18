"""Chat 接口的请求模型（独立于模型/服务导入，便于单测和校验）。"""
from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class ChatHistoryItem(BaseModel):
    role: str = Field(min_length=1, max_length=32)
    content: str = Field(max_length=8000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    history: list[ChatHistoryItem] = Field(default_factory=list, max_length=20)
    system_prompt: Optional[str] = Field(default=None, max_length=4000)
    max_new_tokens: int = Field(default=2048, ge=1, le=4096)
    # 客户端可以自己传 session_id；若不传，服务端会自动生成并返回
    session_id: Optional[str] = Field(default=None, max_length=128)

    @field_validator("message")
    @classmethod
    def _v_msg(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("message 不能为空")
        return v

    @model_validator(mode="after")
    def _v_history(self):
        if sum(len(item.content) for item in self.history) > 16000:
            raise ValueError("history 总长度不能超过 16000 字符")
        return self


class CancelRequest(BaseModel):
    session_id: Optional[str] = None
