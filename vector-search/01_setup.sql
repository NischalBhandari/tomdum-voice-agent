-- Run ONCE on the server as the postgres superuser:
--   sudo -u postgres psql -d tomdum -f 01_setup.sql
--
-- What this does (and does NOT do):
--   * Creates a separate schema called "search". Nothing in your site's "public"
--     schema (businesses, categories, ...) is changed, so Prisma never sees it.
--   * Installs pgvector INSIDE that schema, for the same reason.
--   * Creates one table that holds one embedding per business.
--   * Creates a login role "tomdum_search" that can only READ your site's tables
--     and READ/WRITE the search schema.

CREATE SCHEMA IF NOT EXISTS search;
CREATE EXTENSION IF NOT EXISTS vector SCHEMA search;

CREATE TABLE IF NOT EXISTS search.business_vectors (
    business_id  text PRIMARY KEY,          -- businesses.id (cuid)
    content      text        NOT NULL,      -- the exact text we embedded (handy for debugging)
    content_hash text        NOT NULL,      -- sha256 of content + model; unchanged hash = skip re-embedding
    meta         jsonb       NOT NULL,      -- name, url, category, area, phone... returned by the API
    embedding    search.vector(1024) NOT NULL,  -- 1024 = size of bge-m3 vectors. nomic-embed-text would be 768
    indexed_at   timestamptz NOT NULL DEFAULT now()
);

-- HNSW = an approximate nearest-neighbour index. With cosine distance (<=>),
-- "closest" means "most similar meaning". For a few thousand rows it is instant.
CREATE INDEX IF NOT EXISTS business_vectors_hnsw
    ON search.business_vectors USING hnsw (embedding search.vector_cosine_ops);

-- Role for the indexer and the search API. CHANGE THE PASSWORD.
DO $$ BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'tomdum_search') THEN
        CREATE ROLE tomdum_search LOGIN PASSWORD 'change_me';
    END IF;
END $$;

GRANT CONNECT ON DATABASE tomdum TO tomdum_search;
GRANT USAGE ON SCHEMA public TO tomdum_search;
GRANT SELECT ON public.businesses, public.categories, public.areas,
                public.reviews, public.external_reviews, public.business_insights
      TO tomdum_search;
GRANT USAGE ON SCHEMA search TO tomdum_search;
GRANT SELECT, INSERT, UPDATE, DELETE ON search.business_vectors TO tomdum_search;
ALTER ROLE tomdum_search SET search_path = search, public;
