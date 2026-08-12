from langchain_chroma import Chroma
import os
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


class ParentChromaService:

    def __init__(
        self,
        embedding: Embeddings,
    ):

        self.db = Chroma(
            collection_name="migration_parents",
            embedding_function=embedding,
            persist_directory=os.getenv("CHROMA_PERSIST_DIRECTORY", "./chroma_db"),
        )

    def add_documents(
        self,
        documents: list[Document],
    ):
        self.db.add_documents(documents)

    def get_document(
        self,
        parent_id: str,
    ) -> Document | None:

        result = self.db.get(
            where={"parent_id": parent_id},
            include=["documents", "metadatas"],
        )

        if len(result["documents"]) == 0:
            return None

        return Document(
            page_content=result["documents"][0],
            metadata=result["metadatas"][0],
        )

    def count(self):

        return self.db._collection.count()
