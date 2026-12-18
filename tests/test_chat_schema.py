import pytest
from pydantic import ValidationError

from routers.chat_schema import ChatHistoryItem, ChatRequest


def test_chat_request_accepts_normal_input():
    req = ChatRequest(message="你好", max_new_tokens=512, history=[
        ChatHistoryItem(role="user", content="hi")
    ])
    assert req.max_new_tokens == 512


def test_chat_request_rejects_unbounded_inputs():
    with pytest.raises(ValidationError):
        ChatRequest(message="x", max_new_tokens=4097)
    with pytest.raises(ValidationError):
        ChatRequest(message="x", system_prompt="x" * 4001)
    with pytest.raises(ValidationError):
        ChatRequest(message="x", history=[
            ChatHistoryItem(role="user", content="x") for _ in range(21)
        ])
    with pytest.raises(ValidationError):
        ChatRequest(message="x", history=[
            ChatHistoryItem(role="user", content="x" * 8000),
            ChatHistoryItem(role="user", content="x" * 8000),
            ChatHistoryItem(role="user", content="x"),
        ])
