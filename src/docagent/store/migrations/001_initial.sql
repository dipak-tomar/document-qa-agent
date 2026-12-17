-- Initial schema (what the project shipped with before hybrid search).
-- {dim} is replaced with the embedding dimension when the migration runs.
CREATE TABLE IF NOT EXISTS documents (
    id text PRIMARY KEY,
    filename text NOT NULL,
    sha256 text NOT NULL UNIQUE,
    num_pages int NOT NULL,
    ocr_pages int[] NOT NULL DEFAULT '{}',
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS pages (
    doc_id text NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_no int NOT NULL,
    text text NOT NULL,
    ocr boolean NOT NULL DEFAULT false,
    PRIMARY KEY (doc_id, page_no)
);
CREATE TABLE IF NOT EXISTS chunks (
    id text PRIMARY KEY,
    doc_id text NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_no int NOT NULL,
    chunk_index int NOT NULL,
    text text NOT NULL,
    embedding vector({dim}) NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_doc_id ON chunks (doc_id);
