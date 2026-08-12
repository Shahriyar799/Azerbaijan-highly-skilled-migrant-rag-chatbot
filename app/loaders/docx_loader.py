from langchain_community.document_loaders import Docx2txtLoader


class DocxLoader:

    def load(self, path: str):

        loader = Docx2txtLoader(
            path,
            # mode="single"
        )

        documents = loader.load()

        return documents