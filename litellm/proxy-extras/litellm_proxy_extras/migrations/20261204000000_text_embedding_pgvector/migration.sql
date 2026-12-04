SET LOCAL lock_timeout = '10s';

-- Needs a Postgres with pgvector installed (for example the pgvector/pgvector image).
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS "LiteLLM_TextEmbedding" (
    "model" TEXT NOT NULL,
    "text_hash" TEXT NOT NULL,
    "embedding" vector NOT NULL,
    "updated_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT "LiteLLM_TextEmbedding_pkey" PRIMARY KEY ("model","text_hash")
);
