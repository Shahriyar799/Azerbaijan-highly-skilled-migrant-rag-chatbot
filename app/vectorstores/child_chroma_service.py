from langchain_chroma import Chroma
import os
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


class ChildChromaService:

    def __init__(
        self,
        embedding: Embeddings,
    ):

        self.embedding = embedding

        self.db = Chroma(
            collection_name="migration_children",
            embedding_function=embedding,
            persist_directory=os.getenv("CHROMA_PERSIST_DIRECTORY", "./chroma_db"),
        )

    def add_documents(
        self,
        documents: list[Document],
        batch_size: int = 100,
    ):

        total = len(documents)

        for i in range(0, total, batch_size):

            batch = documents[i:i + batch_size]

            print(
                f"Indexing batch {i // batch_size + 1}/"
                f"{(total + batch_size - 1) // batch_size}"
            )

            self.db.add_documents(batch)

        # print("Child chunks indexed.")

    def similarity_search(
        self,
        query: str,
        k: int = 5,
    ) -> list[Document]:

        return self.db.similarity_search(
            query=query,
            k=k,
        )

    def similarity_search_by_vector(self, embedding: list[float], k: int = 10) -> list[Document]:
        return self.db.similarity_search_by_vector(embedding=embedding, k=k)

    def get_all_documents(
        self,
    ) -> list[Document]:

        data = self.db.get(
            include=["documents", "metadatas"],
        )

        documents = []

        for text, metadata in zip(
            data["documents"],
            data["metadatas"],
        ):
            documents.append(
                Document(
                    page_content=text,
                    metadata=metadata,
                )
            )

        return documents

    # ---------------------------------------------------------
    # TEMPORARY DIAGNOSTIC METHOD
    # ---------------------------------------------------------

    def search_text(
        self,
        text: str,
        limit: int = 10,
    ) -> list[Document]:

        data = self.db.get(
            include=["documents", "metadatas"],
        )

        matches = []

        search_text = text.lower()

        for document, metadata in zip(
            data["documents"],
            data["metadatas"],
        ):

            if search_text in document.lower():

                matches.append(
                    Document(
                        page_content=document,
                        metadata=metadata,
                    )
                )

                if len(matches) >= limit:
                    break

        return matches
