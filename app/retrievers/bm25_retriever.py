from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document


class BM25Service:

    def __init__(self):

        self.retriever = None
        self.documents: list[Document] = []

    def build(
        self,
        documents: list[Document],
    ):

        self.documents = list(documents)
        self.retriever = BM25Retriever.from_documents(
            self.documents
        )

    def retrieve(
        self,
        query: str,
        k: int = 3,
    ) -> list[Document]:

        if self.retriever is None:

            raise RuntimeError(
                "BM25Retriever has not been built. "
                "Call build(documents) before retrieval."
            )

        self.retriever.k = k

        return self.retriever.invoke(query)

    def retrieve_with_scores(self, query: str, k: int = 3) -> list[tuple[Document, float]]:
        """Return BM25 documents with native Okapi scores for evaluation traces."""
        if self.retriever is None:
            raise RuntimeError("BM25Retriever has not been built.")
        processed = self.retriever.preprocess_func(query)
        scores = self.retriever.vectorizer.get_scores(processed)
        ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)[:k]
        return [(self.documents[index], float(score)) for index, score in ranked]
