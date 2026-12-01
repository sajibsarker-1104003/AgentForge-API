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
