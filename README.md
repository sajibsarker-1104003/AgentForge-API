# AgentForge — Technical Documentation & Test Report

## 1. Overview
**AgentForge** is a multi-agent orchestration service built with **FastAPI**, **LangGraph**, **LangChain (`langchain-google-genai` / `langchain-ollama`)**, and **ChromaDB**. It coordinates a `supervisor` node with specialized worker nodes (`researcher`, `coder`, `critic`) while maintaining short-term session context and long-term vector memory.

## 2. Gemini Migration & Reliability Fixes
When migrating from local Ollama models to Gemini (`gemini-3.5-flash-lite`), three runtime issues were resolved:
1. **Content Block Normalization (`extract_text` in `app/core/llm.py`):** Gemini responses can return `list` objects containing text/metadata dicts instead of plain `str`. `extract_text()` normalizes strings, content-block lists, dictionaries, and objects into clean strings for routing, memory storage, and Pydantic `ChatResponse.answer` validation.
2. **Gemini Last-Turn Prefilling Guard (`_ensure_valid_last_turn` in `app/agents/graph.py`):** Models such as `gemini-3.5-flash-lite` reject requests ending on a non-tool `AIMessage`. `_ensure_valid_last_turn()` appends a continuation `HumanMessage` when needed before invoking the model.
3. **ChromaDB & API Serialization Consistency (`app/memory/store.py` & `app/main.py`):** Both `MemoryStore.add_memory()` and `/chat` response construction normalize text via `extract_text()`, preventing ChromaDB `Expected document to be a str` errors and Pydantic `string_type` validation errors.

## 3. Project Structure
- `app/config.py`: Runtime settings (`GOOGLE_API_KEY`, `GEMINI_MODEL`, Ollama fallback settings, ChromaDB directory).
- `app/core/llm.py`: `extract_text()`, `get_llm()`, `check_ollama()`, and `format_messages()`.
- `app/agents/graph.py`: `AgentState`, `supervisor_node()`, `create_agent_node()`, `route_supervisor()`, and `build_agent_graph()`.
- `app/memory/store.py`: `MemoryStore` backed by ChromaDB persistent storage and per-session short-term history.
- `app/main.py`: FastAPI application exposing `GET /health` and `POST /chat`.
- `tests/test_agentforge.py`: Automated pytest suite covering normalization, turn guard, ChromaDB memory persistence, LangGraph execution, and FastAPI endpoints.

## 4. Running Locally
```bash
source venv/bin/activate
export GOOGLE_API_KEY="your-api-key"
export GEMINI_MODEL="gemini-3.5-flash-lite"
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

# Full Project Test Case Summary

| Test ID | Module / Endpoint | Scenario | Expected Result | Status |
| :--- | :--- | :--- | :--- | :--- |
| **TC-01** | `app/core/llm.py` (`extract_text`) | Handles `None`, `str`, Gemini block lists, dicts with `text`/`content`, and fallback types | Returns clean plain `str` without raising `AttributeError` | **PASS** |
| **TC-02** | `app/core/llm.py` (`format_messages`) | Converts `system`, `user`, and `assistant` messages (including block list content) | Returns LangChain `SystemMessage`, `HumanMessage`, `AIMessage` with string content | **PASS** |
| **TC-03** | `app/agents/graph.py` (`_ensure_valid_last_turn`) | Trailing `AIMessage` without `tool_calls` before LLM invoke | Appends a `HumanMessage` so Gemini prefilling restriction is satisfied | **PASS** |
| **TC-04** | `app/memory/store.py` (`MemoryStore`) | Stores Gemini block list content in ChromaDB and short-term cache | Persists plain `str` document in ChromaDB and retrieves short-term item | **PASS** |
| **TC-05** | `app/agents/graph.py` (`build_agent_graph`) | Runs `supervisor` routing with mocked Gemini block output | Completes graph execution and produces extractable answer text | **PASS** |
| **TC-06** | `app/main.py` (`GET /health`) | Health probe request to FastAPI test client | Returns `200 OK` with `{"status": "ok", ...}` | **PASS** |
| **TC-07** | `app/main.py` (`POST /chat`) | End-to-end chat request returning `200 OK` with normalized string `answer` | Returns `200 OK`, `status: "completed"`, and valid string `answer` | **PASS** |
