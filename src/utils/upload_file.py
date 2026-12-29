from typing import List, Tuple, Optional
from utils.load_config import LoadConfig
from serve import R2Storage
from utils.prepare_vectordb import PrepareVectorDB
from utils.summarizer import Summarizer
from langchain_chroma import Chroma

APPCFG = LoadConfig()

class UploadFile:
  @staticmethod
  def process_uploaded_files(
    files_dir: List[str],
    chatbot: List[dict],
    rag_with_dropdown: str
  ) -> Tuple[str, List[dict], Optional[Chroma]]:
    r2_storage = R2Storage(bucket_name=APPCFG.cloudflare_bucket_name)
    uploaded_keys = r2_storage.upload_files(file_paths=files_dir, prefix="uploaded/")

    document_paths = dict(zip(files_dir, uploaded_keys))

    uploaded_vectordb = None

    if rag_with_dropdown == "Upload doc: Process for RAG":
      prepare_vectordb_instance = PrepareVectorDB(
        document_paths=document_paths,
        embedding_model=APPCFG.openai_embeddings,
        chunk_size=APPCFG.chunk_size,
        chunk_overlap=APPCFG.chunk_overlap,
        persist_vectordb=False
      )
      uploaded_vectordb = prepare_vectordb_instance.prepare_and_save_vectordb()
      chatbot.append({
        "role": "assistant",
        "content": "Uploaded files are ready. Please ask your question."
      })
    elif rag_with_dropdown == "Upload doc: Give full summary":
      final_summary = Summarizer.summarize_the_pdf(
        file_dir=files_dir[0],
        max_final_token=APPCFG.max_final_token,
        token_threshold=APPCFG.token_threshold,
        gpt_model=APPCFG.llm_engine,
        temperature=APPCFG.temperature,
        summarizer_llm_system_role=APPCFG.summarizer_llm_system_role,
        final_summarizer_llm_system_role=APPCFG.final_summarizer_llm_system_role,
        character_overlap=APPCFG.character_overlap
      )
      chatbot.append({"role": "assistant", "content": final_summary})
    else:
      chatbot.append({
        "role": "assistant",
        "content": "If you would like to upload a PDF, please select your desired action in 'rag_with' dropdown."
      })

    return "", chatbot, uploaded_vectordb
