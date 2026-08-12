from langchain_core.documents import Document


class ContextFormatter:

    def format(
        self,
        documents: list[Document],
    ) -> str:

        sections = []

        for i, doc in enumerate(documents, start=1):

            metadata = doc.metadata

            article = metadata.get("article_number")
            subsection = metadata.get("subsection_number")

            section = f"""
==================================================
DOCUMENT {i}

Document:
{metadata.get("document_name", "Unknown")}

Article: {article or "Unknown"}{("." + subsection) if subsection else ""}

Category:
{metadata.get("category", "Unknown")}

Parent Index:
{metadata.get("parent_index", "-")}

Content:

{doc.page_content}
==================================================
"""

            sections.append(section)

        return "\n".join(sections)
