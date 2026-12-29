import pytest
from openai import OpenAI
from langchain_openai import OpenAIEmbeddings

@pytest.fixture
def cfg() -> None:
  from utils.load_config import LoadConfig
  return LoadConfig()

def test_llm_engine_is_openrouter_free(cfg) -> None:
  assert cfg.llm_engine == "openrouter/free"

def test_openrouter_client_configured(cfg) -> None:
  assert isinstance(cfg.openai_client, OpenAI)
  assert str(cfg.openai_client.base_url).rstrip("/") == "https://openrouter.ai/api/v1"

def test_embedding_model_configured(cfg) -> None:
  assert isinstance(cfg.openai_embeddings, OpenAIEmbeddings)
  assert cfg.openai_embeddings.model == "gemini-embedding-001"

def test_embedding_gemini_endpoint(cfg) -> None:
  assert (
    str(cfg.openai_embeddings.openai_api_base).rstrip("/")
    == "https://generativelanguage.googleapis.com/v1beta/openai"
  )

def test_retrieval_k_loaded(cfg) -> None:
  assert isinstance(cfg.k, int) and cfg.k > 0

def test_chunk_config_loaded(cfg) -> None:
  assert isinstance(cfg.chunk_size, int) and cfg.chunk_size > 0
  assert isinstance(cfg.chunk_overlap, int) and cfg.chunk_overlap > 0

def test_memory_pairs_loaded(cfg) -> None:
  assert isinstance(cfg.number_of_q_a_pairs, int) and cfg.number_of_q_a_pairs > 0