import os
import tempfile
import shutil
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.outputs import ChatResult, ChatGeneration

from app.core.llm import extract_text, format_messages
from app.agents.graph import build_agent_graph, _ensure_valid_last_turn
from app.memory.store import MemoryStore


class MockGeminiBlockLLM(BaseChatModel):
    """Deterministic fake LLM returning Gemini-style content block lists and tool calls."""

    mode: str = "final"

    @property
    def _llm_type(self) -> str:
        return "mock_gemini_block_llm"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        if self.mode == "tool_then_final" and len(messages) <= 3:
            ai_msg = AIMessage(
                content=[{"type": "text", "text": "Let me use a tool to check."}],
                tool_calls=[{"id": "call_1", "name": "calculator_tool", "args": {"expr": "6 * 7"}}],
            )
            return ChatResult(generations=[ChatGeneration(message=ai_msg)])

        block_content = [
            {
                "type": "text",
                "text": "AgentForge coordinates specialized AI agents to solve multi-step tasks reliably.",
                "extras": {"signature": "mock_sig_123"},
            }
        ]
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=block_content))])


def test_extract_text_handles_all_formats():
    assert extract_text(None) == ""
    assert extract_text("hello") == "hello"
    assert extract_text([{"type": "text", "text": "Part 1 "}, {"type": "text", "text": "Part 2"}]) == "Part 1 Part 2"
    assert extract_text(["raw ", {"content": "dict_content"}]) == "raw dict_content"
    assert extract_text(123) == "123"


def test_format_messages_normalizes_roles():
    class Msg:
        def __init__(self, role, content):
            self.role = role
            self.content = content

    lc_msgs = format_messages([
        Msg("system", "Sys"),
        Msg("user", [{"type": "text", "text": "Hi"}]),
        Msg("assistant", "Hello"),
    ])
    assert len(lc_msgs) == 3
    assert lc_msgs[0].content == "Sys"
    assert lc_msgs[1].content == "Hi"
    assert lc_msgs[2].content == "Hello"


def test_ensure_valid_last_turn_prevents_prefill_error():
    msgs = [HumanMessage(content="Hi"), AIMessage(content="Draft reply")]
    fixed = _ensure_valid_last_turn(msgs)
    assert isinstance(fixed[-1], HumanMessage)


def test_memory_store_persists_normalized_string():
    tmpdir = tempfile.mkdtemp(prefix="af_chroma_test_")
    try:
        store = MemoryStore(persist_dir=tmpdir, max_items=5)
        doc_id = store.add_memory(
            session_id="sess_1",
            content=[{"type": "text", "text": "Normalized memory entry"}],
            role="assistant",
        )
        assert isinstance(doc_id, str) and len(doc_id) > 0
        recent = store.get_short_term("sess_1", limit=5)
        assert len(recent) == 1
        assert recent[0]["content"] == "Normalized memory entry"
        res = store.collection.get(ids=[doc_id])
        assert res["documents"] == ["Normalized memory entry"]
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_graph_execution_with_mock_gemini_blocks():
    graph = build_agent_graph(tools=None, llm_override=MockGeminiBlockLLM())
    out = graph.invoke({
        "messages": [HumanMessage(content="What is AgentForge?")],
        "session_id": "graph_test",
        "iteration": 0,
        "max_iterations": 3,
        "use_tools": False,
        "next_agent": "end",
    })
    assert out["iteration"] >= 1
    last_text = extract_text(out["messages"][-1].content)
    assert "AgentForge" in last_text


def test_fastapi_health_and_chat_endpoint(monkeypatch):
    import app.main as main_mod

    tmpdir = tempfile.mkdtemp(prefix="af_api_chroma_")
    try:
        test_store = MemoryStore(persist_dir=tmpdir, max_items=10)
        test_graph = build_agent_graph(tools=None, llm_override=MockGeminiBlockLLM())
        monkeypatch.setattr(main_mod, "memory_store", test_store)
        monkeypatch.setattr(main_mod, "agent_graph", test_graph)

        client = TestClient(main_mod.app)
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"

        chat_resp = client.post(
            "/chat",
            json={
                "message": "Reply in one short sentence: what is AgentForge?",
                "session_id": "test_200_ok",
                "max_iterations": 2,
                "use_tools": False,
            },
        )
        assert chat_resp.status_code == 200
        data = chat_resp.json()
        assert data["status"] == "completed"
        assert isinstance(data["answer"], str)
        assert "AgentForge" in data["answer"]
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
