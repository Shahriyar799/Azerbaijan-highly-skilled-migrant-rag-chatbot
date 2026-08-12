from app.core.dependencies import get_indexing_service


def main():

    service = get_indexing_service()

    service.index_document(
        file_path="data/residence/TemporaryResidence.docx",
        category="residence",
    )

    print("✅ Document indexed successfully!")


if __name__ == "__main__":
    main()