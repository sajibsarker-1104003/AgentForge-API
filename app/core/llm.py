from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from app.config import settings
import httpx
import os
from typing import Optional, Any


def extract_text(content: Any) -> str:
    """Normalize LLM message content (str, Gemini content block list, or object) to plain str."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
            else:
                text_attr = getattr(item, "text", None)
                if isinstance(text_attr, str):
                    parts.append(text_attr)
        return "".join(parts)
    return str(content)


def get_llm(temperature: Optional[float] = None):
    """Get Gemini LLM if GOOGLE_API_KEY is configured, otherwise fallback to Ollama."""
    temp = temperature if temperature is not None else settings.ollama_temperature
    api_key = settings.google_api_key or os.getenv("GOOGLE_API_KEY")

    if api_key:
        model = settings.gemini_model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        return ChatGoogleGenerativeAI(
            model=model,
            google_api_key=api_key,
            temperature=temp,
            max_retries=2,
        )

    return ChatOllama(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        temperature=temp,
        num_ctx=8192,
    )


async def check_ollama() -> bool:
    """Check if Ollama is running and model is available."""
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{settings.ollama_base_url}/api/tags")
            if resp.status_code == 200:
                models = resp.json().get("models", [])
                model_names = [m.get("name", "") for m in models]
                target = settings.ollama_model.split(":")[0]
                return any(target in name for name in model_names)
            return False
    except Exception:
        return False


def format_messages(messages: list) -> list:
    """Convert ChatMessage objects to LangChain message instances."""
    lc_messages = []
    for msg in messages:
        role = getattr(msg, "role", None) if not isinstance(msg, dict) else msg.get("role")
        content = getattr(msg, "content", None) if not isinstance(msg, dict) else msg.get("content")
        safe_content = extract_text(content)
        if role == "user":
            lc_messages.append(HumanMessage(content=safe_content))
        elif role == "assistant":
            lc_messages.append(AIMessage(content=safe_content))
        elif role == "system":
            lc_messages.append(SystemMessage(content=safe_content))
    return lc_messages
