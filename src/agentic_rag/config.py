"""Configuração central do projeto, lida do arquivo .env.

Todos os módulos importam `settings` daqui, para que nenhum valor
(chave de API, nome de modelo, limiar) fique espalhado pelo código.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

RAIZ = Path(__file__).resolve().parents[2]
load_dotenv(RAIZ / ".env")


def _env(nome: str, padrao: str = "") -> str:
    return os.getenv(nome, padrao).strip()


class Settings:
    # Caminhos
    raiz: Path = RAIZ
    dir_acervo: Path = RAIZ / "data" / "raw"
    dir_eval: Path = RAIZ / "eval"
    dir_logs: Path = RAIZ / "logs"

    # LLM
    llm_provider: str = _env("LLM_PROVIDER", "groq")
    llm_model: str = _env("LLM_MODEL")
    llm_temperature: float = float(_env("LLM_TEMPERATURE", "0"))
    llm_reasoning_effort: str = _env("LLM_REASONING_EFFORT", "low")   # só para modelos de raciocínio (gpt-oss)
    groq_api_key: str = _env("GROQ_API_KEY")
    gemini_api_key: str = _env("GEMINI_API_KEY")
    ollama_base_url: str = _env("OLLAMA_BASE_URL", "http://localhost:11434")

    # LLM-juiz
    judge_provider: str = _env("JUDGE_PROVIDER", "gemini")
    judge_model: str = _env("JUDGE_MODEL")

    # Qdrant
    qdrant_mode: str = _env("QDRANT_MODE", "server")
    qdrant_url: str = _env("QDRANT_URL", "http://localhost:6333")
    qdrant_local_path: str = _env("QDRANT_LOCAL_PATH", "./qdrant_local")
    qdrant_collection: str = _env("QDRANT_COLLECTION", "normas_nordeste")
    chroma_path: str = _env("CHROMA_PATH", "./chroma_db")

    # Modelos
    embedding_model: str = _env("EMBEDDING_MODEL", "BAAI/bge-m3")
    reranker_model: str = _env("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
    device: str = _env("DEVICE", "cpu")

    # Recuperação
    top_k_candidatos: int = int(_env("TOP_K_CANDIDATOS", "20"))
    top_k_final: int = int(_env("TOP_K_FINAL", "5"))
    limiar_reranker: float = float(_env("LIMIAR_RERANKER", "0.1"))
    max_reformulacoes: int = int(_env("MAX_REFORMULACOES", "2"))
    rrf_k: int = int(_env("RRF_K", "60"))


settings = Settings()
