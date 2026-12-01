from typing import TypedDict, Annotated, List, Dict, Any, Optional
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, BaseMessage
import operator

from app.core.llm import get_llm, extract_text
from app.memory.store import memory_store


class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]
    session_id: str
    iteration: int
    max_iterations: int
    use_tools: bool
    next_agent: str


SUPERVISOR_PROMPT = """You are the AgentForge Supervisor.
Decide whether to route to:
- researcher: when external information or research is needed
- coder: when writing code, calculations, or Python execution is needed
- critic: when reviewing or checking work is needed
- end: when you can provide the final answer directly.
"""


def _ensure_valid_last_turn(messages: List[BaseMessage]) -> List[BaseMessage]:
    """Ensure Gemini does not fail on trailing AIMessage without a following user/tool turn."""
    prepared = list(messages)
    if prepared and isinstance(prepared[-1], AIMessage) and not getattr(prepared[-1], "tool_calls", None):
        prepared.append(HumanMessage(content="Please proceed with the response."))
    return prepared


def create_agent_node(system_prompt: str, name: str, llm_override: Any = None):
    """Factory for specialized agent nodes."""
    def agent_node(state: AgentState):
        messages = state.get("messages", [])
        full_messages: List[BaseMessage] = [SystemMessage(content=system_prompt)] + list(messages)
        full_messages = _ensure_valid_last_turn(full_messages)

        llm = llm_override if llm_override is not None else get_llm()
        response = llm.invoke(full_messages)

        return {
            "messages": [response],
            "iteration": state.get("iteration", 0) + 1,
        }

    agent_node.__name__ = f"{name}_node"
    return agent_node


def supervisor_node(state: AgentState, llm_override: Any = None):
    """Supervisor decides the next action or final response."""
    messages = state.get("messages", [])
    full_messages: List[BaseMessage] = [SystemMessage(content=SUPERVISOR_PROMPT)] + list(messages)

    session_id = state.get("session_id", "default")
    short_term = memory_store.get_short_term(session_id, limit=6)
    if short_term:
        memory_text = "\n".join(
            [f"{m.get('role', 'unknown')}: {extract_text(m.get('content', ''))[:200]}" for m in short_term[-4:]]
        )
        full_messages.insert(1, SystemMessage(content=f"Recent conversation memory:\n{memory_text}"))

    full_messages = _ensure_valid_last_turn(full_messages)
    llm = llm_override if llm_override is not None else get_llm()
    response = llm.invoke(full_messages)

    raw_text = extract_text(response.content)
    content = raw_text.lower()

    next_agent = "end"
    if state.get("use_tools", True):
        if getattr(response, "tool_calls", None):
            next_agent = "tools"
        elif "researcher" in content or "research" in content:
            next_agent = "researcher"
        elif "coder" in content or "calculate" in content or "python" in content:
            next_agent = "coder"
        elif "critic" in content or "review" in content:
            next_agent = "critic"

    return {
        "messages": [response],
        "next_agent": next_agent,
        "iteration": state.get("iteration", 0) + 1,
    }


def route_supervisor(state: AgentState) -> str:
    if state.get("iteration", 0) >= state.get("max_iterations", 5):
        return "end"
    return state.get("next_agent", "end")


def build_agent_graph(tools: Optional[List[Any]] = None, llm_override: Any = None):
    """Build and compile the AgentForge LangGraph workflow."""
    graph = StateGraph(AgentState)

    graph.add_node("supervisor", lambda s: supervisor_node(s, llm_override=llm_override))
    graph.add_node(
        "researcher",
        create_agent_node("You are a thorough research assistant.", "researcher", llm_override=llm_override),
    )
    graph.add_node(
        "coder",
        create_agent_node("You are a careful software engineer and data analyst.", "coder", llm_override=llm_override),
    )
    graph.add_node(
        "critic",
        create_agent_node("You are a strict quality and accuracy reviewer.", "critic", llm_override=llm_override),
    )

    if tools:
        graph.add_node("tools", ToolNode(tools))

    graph.set_entry_point("supervisor")

    conditional_map = {
        "researcher": "researcher",
        "coder": "coder",
        "critic": "critic",
        "end": END,
    }
    if tools:
        conditional_map["tools"] = "tools"

    graph.add_conditional_edges("supervisor", route_supervisor, conditional_map)

    for worker in ["researcher", "coder", "critic"]:
        graph.add_edge(worker, "supervisor")

    if tools:
        graph.add_edge("tools", "supervisor")

    return graph.compile()


agent_graph = build_agent_graph()
