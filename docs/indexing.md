# Indexing

`LegalArticleParser` recognizes sections, chapters, `Maddə`, numbered subsections (including `45.1.4-1`) and amendment history. It preserves source text and creates one logical parent per article, with subsection-aware children for long articles. Amendment history is labelled and should be filtered from ordinary substantive retrieval.

Run `python scripts/reindex_legal.py --index-dir chroma_db_v2`. The command refuses a nonempty target, so it does not replace production data. Validate the printed report, switch `CHROMA_PERSIST_DIRECTORY`, and retain the old directory for rollback.
