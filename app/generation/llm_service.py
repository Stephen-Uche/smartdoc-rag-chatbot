from langchain_openai import ChatOpenAI

from app.config import settings


def create_llm() -> ChatOpenAI:
    settings.validate()
    return ChatOpenAI(
        model=settings.chat_model,
        temperature=0,
        api_key=settings.openai_api_key,
    )
