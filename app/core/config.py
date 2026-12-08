"""
app/core/config.py
Centralised settings loaded from .env
"""

from functools import lru_cache
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Models
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_model: str = "llama-3.1-8b-instant"

    # Vector DB
    chroma_persist_dir: str = "./data/chroma_db"
    chroma_collection: str = "medintel_docs"

    # Chunking
    chunk_size: int = 512
    chunk_overlap: int = 64

    # Retrieval
    top_k_docs: int = 4
    confidence_threshold: float = 0.35

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: List[str] = ["http://localhost:8501"]

    # Frontend
    streamlit_port: int = 8501
    api_base_url: str = "http://localhost:8000"

    # Supabase
    supabase_url: str
    supabase_service_key: str
    supabase_db_url: str

    groq_api_key: str
    
    # Pydantic v2 config
    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=False,
        extra="ignore"
    )


@lru_cache()
def get_settings() -> Settings:
    return Settings()