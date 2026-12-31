CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS memories (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    content TEXT NOT NULL CHECK (length(trim(content)) > 0),
    embedding VECTOR(768) NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    supersedes_id UUID REFERENCES memories(id),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS memories_active_idx ON memories (is_active);
CREATE INDEX IF NOT EXISTS memories_embedding_hnsw_idx
    ON memories USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS memories_search_vector_gin_idx
    ON memories USING gin (to_tsvector('english', content));

CREATE TABLE IF NOT EXISTS memory_events (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    memory_id UUID REFERENCES memories(id),
    event_type TEXT NOT NULL CHECK (event_type IN ('ADD', 'UPDATE', 'DELETE', 'NOOP')),
    details JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS memory_events_memory_id_idx ON memory_events (memory_id);
CREATE INDEX IF NOT EXISTS memory_events_created_at_idx ON memory_events (created_at DESC);
