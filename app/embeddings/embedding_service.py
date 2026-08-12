from sentence_transformers import SentenceTransformer
from langchain_core.embeddings import Embeddings
import os


class EmbeddingService(Embeddings):

    def __init__(self):
        print("Loading BGE-M3 model...")
        local_files_only = os.getenv("HF_LOCAL_FILES_ONLY", "true").lower() == "true"
        self.model = SentenceTransformer(
            "BAAI/bge-m3",
            trust_remote_code=True,
            local_files_only=local_files_only,
        )

    def embed_documents(self, texts):
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            batch_size=32,
            show_progress_bar=False,
        )
        return embeddings.tolist()

    def embed_query(self, text):
        embedding = self.model.encode(
            text,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embedding.tolist()
