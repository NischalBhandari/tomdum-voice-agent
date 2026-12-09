"""
Tiny LAN search API over search.business_vectors.

    uvicorn search_api:app --host 0.0.0.0 --port 8100

    GET /search?q=where can I buy a rug near the stupa&area=Boudha&limit=5
    GET /health

How a search works:
  1. Turn the question into a vector with the SAME model used for the listings.
  2. Ask Postgres for the rows whose vectors are closest (<=> is cosine distance).
  3. Return their meta, plus score = 1 - distance (1.0 = identical meaning).
"""
import psycopg
from fastapi import FastAPI, Header, HTTPException, Query
from psycopg.rows import dict_row

from common import API_KEY, DB_URL, MODEL, embed, to_pgvector

app = FastAPI(title="Tomdum search")

SEARCH_SQL = """
SELECT meta, 1 - (embedding <=> %(v)s::search.vector) AS score
FROM search.business_vectors
WHERE (%(area)s = '' OR meta->>'area' ILIKE %(area)s)
  AND (%(cat)s = '' OR meta->>'category_slug' = %(cat)s OR meta->>'category' ILIKE %(cat)s
                    OR meta->>'category_group' ILIKE %(cat)s)
ORDER BY embedding <=> %(v)s::search.vector
LIMIT %(limit)s
"""


def check_key(key: str | None) -> None:
    if API_KEY and key != API_KEY:
        raise HTTPException(401, "bad or missing X-API-Key")


@app.get("/health")
def health():
    with psycopg.connect(DB_URL) as conn:
        n = conn.execute("SELECT count(*) FROM search.business_vectors").fetchone()[0]
    return {"ok": True, "model": MODEL, "businesses_indexed": n}


@app.get("/search")
def search(q: str = Query(..., min_length=2, max_length=300),
           area: str = "", category: str = "",
           limit: int = Query(5, ge=1, le=30),
           min_score: float = Query(0.0, ge=0, le=1),
           x_api_key: str | None = Header(None)):
    check_key(x_api_key)
    vec = to_pgvector(embed([q])[0])
    with psycopg.connect(DB_URL, row_factory=dict_row) as conn:
        conn.execute("SET hnsw.ef_search = 100")  # look a bit wider so filters still leave enough results
        rows = conn.execute(SEARCH_SQL, {"v": vec, "area": area.strip(), "cat": category.strip(),
                                         "limit": limit}).fetchall()
    return {"query": q, "results": [{**r["meta"], "score": round(r["score"], 3)}
                                    for r in rows if r["score"] >= min_score]}
