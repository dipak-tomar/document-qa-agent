-- Keyword search and metadata filters.
--
-- tsv is a generated column, so Postgres fills it for rows that already exist (the ALTER
-- rewrites the table once) and keeps it in sync on every insert; no application code writes it.
-- The 'english' configuration lowercases, drops stopwords and applies the Snowball stemmer.
ALTER TABLE chunks
    ADD COLUMN IF NOT EXISTS tsv tsvector GENERATED ALWAYS AS (to_tsvector('english'::regconfig, text)) STORED;
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);

-- Optional document metadata for retrieval filters (supplied at upload time).
ALTER TABLE documents ADD COLUMN IF NOT EXISTS doc_type text;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS doc_date date;
CREATE INDEX IF NOT EXISTS documents_doc_type ON documents (doc_type);
CREATE INDEX IF NOT EXISTS documents_doc_date ON documents (doc_date);
