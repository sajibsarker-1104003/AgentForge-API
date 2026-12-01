from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage

from app.core.llm import extract_text
from app.agents.graph import agent_graph
from app.memory.store import memory_store


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str = Field(default="default")
    max_iterations: int = Field(default=5, ge=1, le=25)
    use_tools: bool = Field(default=False)


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    status: str
    steps: List[Dict[str, Any]] = Field(default_factory=list)
    tool_calls: List[Dict[str, Any]] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: str
    model: str


app = FastAPI(title="AgentForge API", version="1.0.0")


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    from app.config import settings
    active_model = settings.gemini_model if getattr(settings, "google_api_key", None) else settings.ollama_model
    return HealthResponse(status="ok", model=active_model)


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest) -> ChatResponse:
    try:
        memory_store.add_memory(req.session_id, req.message, role="user")

        state_input = {
            "messages": [HumanMessage(content=req.message)],
            "session_id": req.session_id,
            "iteration": 0,
            "max_iterations": req.max_iterations,
            "use_tools": req.use_tools,
            "next_agent": "end",
        }

        result = agent_graph.invoke(state_input)
        final_messages = result.get("messages", [])

        answer = ""
        for msg in reversed(final_messages):
            if hasattr(msg, "content") and msg.content and not getattr(msg, "tool_calls", None):
                answer = extract_text(msg.content)
                break

        memory_store.add_memory(req.session_id, answer, role="assistant")

        tool_calls: List[Dict[str, Any]] = []
        for msg in final_messages:
            if getattr(msg, "tool_calls", None):
                for tc in msg.tool_calls:
                    if isinstance(tc, dict):
                        tool_calls.append({"name": tc.get("name"), "args": tc.get("args")})

        return ChatResponse(
            session_id=req.session_id,
            answer=answer,
            status="completed",
            steps=[],
            tool_calls=tool_calls,
            metadata={"iterations": result.get("iteration", 0)},
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}") from exc
