import os
import re
import html
from langchain_chroma import Chroma
from langchain_core.documents import Document
from typing import List, Tuple, Optional
from serve import R2Storage
from utils.load_config import LoadConfig

APPCFG = LoadConfig()

CONCISE_SYSTEM_ROLE = "You are a chatbot. Answer the user's question using only the retrieved content. Limit your response to 2-3 sentences containing only the key information. Do not include source citation."

class Chatbot:
  r2_storage = R2Storage(APPCFG.cloudflare_bucket_name)

  @staticmethod
  def respond(
    chatbot: List[dict],
    message: str,
    data_type: str = "Preprocessed doc",
    temperature: float = 0.0,
    response_mode: str = "Detailed",
    uploaded_vectordb: Optional[Chroma] = None
  ):
    return Chatbot._generate_response(
      chatbot,
      message,
      data_type,
      temperature,
      response_mode,
      uploaded_vectordb,
      r2_storage = Chatbot.r2_storage
    )
  
  @staticmethod
  def _generate_response(
    chatbot: List[dict],
    message: str,
    data_type: str = "Preprocessed doc",
    temperature: float = 0.0,
    response_mode: str = "Detailed",
    uploaded_vectordb: Optional[Chroma] = None,
    r2_storage: Optional[R2Storage] = None

  ) -> Tuple[str, List[dict], Optional[str]]:
    if data_type == "Preprocessed doc":
      db_file = os.path.join(APPCFG.persist_directory, "chroma.sqlite3")
      if os.path.exists(db_file):
        vectordb = Chroma(
          persist_directory=APPCFG.persist_directory,
          embedding_function=APPCFG.openai_embeddings
        )
      else:
        chatbot.append({
          "role": "assistant",
          "content": "VectorDB does not exist. Please first execute the 'build_processed_vectordb.py' module."
        })
        return "", chatbot, None
    elif data_type == "Upload doc: Process for RAG":
      if uploaded_vectordb is not None:
        vectordb = uploaded_vectordb
      else:
        chatbot.append({
          "role": "assistant",
          "content": "No file was uploaded. Please first upload your files using the 'upload' button."
        })
        return "", chatbot, None

    question = "# User new question:\n" + message
    docs = vectordb.similarity_search(query=question, k=APPCFG.k)
    retrieved_content = Chatbot.clean_references(docs, r2_storage)

    recent = chatbot[-(APPCFG.number_of_q_a_pairs * 2):]
    chat_history = "# Chat History:\n" + "".join(
      f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
      for m in recent
    ) + "\n\n"
    prompt = f"{chat_history}{retrieved_content}{question}"

    system_role = (
      CONCISE_SYSTEM_ROLE
      if response_mode == "Concise"
      else APPCFG.llm_system_role
    )

    response = APPCFG.openai_client.chat.completions.create(
      model=APPCFG.llm_engine,
      messages=[
        {"role": "system", "content": system_role},
        {"role": "user", "content": prompt}
      ],
      temperature=temperature
    )

    chatbot.append({"role": "user", "content": message})
    chatbot.append(
      {"role": "assistant", "content": response.choices[0].message.content}
    )

    return "", chatbot, retrieved_content

  @staticmethod
  def clean_references(documents: List[Document], r2_storage: R2Storage) -> str:
    markdown_documents = ""
    for counter, doc in enumerate(documents, start=1):
      content = doc.page_content
      r2_key = doc.metadata.get("source")
      source = os.path.basename(r2_key) if r2_key else "unknown"
      page = doc.metadata.get("page", "unknown")
      content = re.sub(r"\s*<EOS>\s*<pad>\s*", " ", content)
      content = re.sub(r"\s+", " ", content)
      content = html.unescape(content)

      markdown_documents += (
        f"# Retrieved content {counter}:\n"
        f"content\n\n"
        f"Source: {source} | "
        f"Page number: {page} | "
      )

      if r2_key:
        pdf_url = r2_storage.generate_reference_url(r2_key)
        markdown_documents += f"[View PDF] {pdf_url}\n\n"
      else:
        markdown_documents += "\n\n"

    return markdown_documents
      