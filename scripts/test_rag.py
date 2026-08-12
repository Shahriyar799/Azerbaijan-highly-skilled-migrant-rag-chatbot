from app.core.dependencies import (
    get_indexing_service,
    get_chat_service,
)


async def main():

    indexing = get_indexing_service()

    indexing.index_document(
        file_path="data/residence/TemporaryResidence.docx",
        category="residence",
    )

    chat = get_chat_service()

    answer = await chat.ask(
        "Müvəqqəti yaşamaq icazəsini necə ala bilərəm?"
    )

    print("\n")
    print("=" * 80)
    print(answer)
    print("=" * 80)


if __name__ == "__main__":

    import asyncio

    asyncio.run(main())