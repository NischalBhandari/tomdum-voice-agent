"""
Tomdum search API: vector search + keyword matching + area awareness.

    uvicorn search_api:app --host 0.0.0.0 --port 8100

    GET /search?q=can you tell me where I can find the best carpets in Baneshwor
    GET /search?q=carpets&area=Baneshwor&debug=true
    GET /health

How one search works (each step is a function below):
  1. understand()  splits the question into WHAT ("carpets") and WHERE ("Baneshwor").
                   Areas come from your own areas table, so new areas are picked up automatically.
                   Only WHAT is embedded. Embedding the area too made every Baneshwor
                   business look "close", which is why spas beat carpet shops.
  2. score_all()   scores every listing three ways in one SQL query:
                     vec       meaning similarity of WHAT vs the listing (0..1)
                     kw_name   WHAT's words appear in the name or category ("carpet" ~ "Carpets")
                     kw_text   WHAT's words appear anywhere in the listing text (tags, description...)
                   score = vec + 0.15*kw_name + 0.05*kw_text   (+ a little for ratings if they said "best")
  3. A listing is RELEVANT if it has a keyword hit or vec >= MIN_SCORE.
  4. pick()        returns relevant listings in the asked area first. If there aren't enough,
                   it adds the closest relevant ones from other areas (by map distance) and
                   says so in "note". If nothing is relevant at all, results are empty and
                   "note" says so, so the agent can be honest instead of guessing.

Add debug=true to see vec / kw_name / kw_text per result while you tune MIN_SCORE.
"""
import math
import os
import re
import time

import psycopg
from fastapi import FastAPI, Header, HTTPException, Query
from psycopg.rows import dict_row

from common import API_KEY, DB_URL, MODEL, embed, to_pgvector

app = FastAPI(title="Tomdum search")

MIN_SCORE = float(os.environ.get("MIN_SCORE", "0.5"))     # vec needed to count as relevant without a keyword hit

# ---------- 1. understand the question ----------

# Phrases that carry no meaning about WHAT someone wants. Removed before embedding.
FILLER = re.compile(r"""\b(
    (can|could|would|will)\s+you(\s+please)?|please|kindly|tell\s+me|show\s+me|help\s+me|let\s+me\s+know|
    where\s+(can|could|do|should|would)\s+i|where\s+is|where\s+are|where\s+to|is\s+there|are\s+there|
    (i\s+am|i'm|im)\s+looking\s+for|looking\s+for|search\s+for|i\s+(want|need)(\s+to)?|
    find|any|some|the|a|an|good|best|top|nice|famous|popular|near\s+me|nearby|around\s+here|
    in|near|at|around|close\s+to|and|or|me|i|my|where|can|could|you|is|are|there|which|what|how
)\b""", re.X | re.I)
WANTS_BEST = re.compile(r"\b(best|top|good|famous|popular|well[- ]reviewed)\b", re.I)

_areas = {"at": 0.0, "rows": []}


def areas() -> list[dict]:
    """Area names + map centres from the site's areas table, cached for 10 minutes."""
    if time.time() - _areas["at"] > 600:
        with psycopg.connect(DB_URL, row_factory=dict_row) as conn:
            rows = conn.execute("SELECT name, lat, lng FROM public.areas").fetchall()
        # longest first, so "New Baneshwor" wins over "Baneshwor"
        _areas.update(at=time.time(), rows=sorted(rows, key=lambda a: -len(a["name"])))
    return _areas["rows"]


def understand(q: str, area: str = "") -> tuple[str, dict | None]:
    """'best carpets in Baneshwor?' -> ('carpets', {'name': 'Baneshwor', ...})"""
    found = None
    for a in areas():
        if area and a["name"].lower() == area.strip().lower():
            found = a
        pattern = re.compile(rf"\b{re.escape(a['name'])}\b", re.I)
        if pattern.search(q):
            found = found or a
            q = pattern.sub(" ", q)
    if area and not found:
        found = {"name": area.strip(), "lat": None, "lng": None}
    what = FILLER.sub(" ", q)
    what = re.sub(r"[^\w\s'&-]", " ", what)
    what = re.sub(r"\s+", " ", what).strip()
    return (what or q.strip()), found


# ---------- 2. score every listing ----------

SCORE_SQL = """
WITH q AS (
    SELECT %(v)s::search.vector AS v,
           -- turn WHAT into an OR keyword query with English stemming: carpets -> 'carpet'
           (SELECT to_tsquery('simple', string_agg(quote_literal(w), ' | '))
              FROM unnest(tsvector_to_array(to_tsvector('english', %(what)s))) w) AS tsq
)
SELECT b.meta,
       1 - (b.embedding <=> q.v) AS vec,
       coalesce(to_tsvector('english', concat_ws(' ', b.meta->>'name', b.meta->>'category')) @@ q.tsq, false) AS kw_name,
       coalesce(to_tsvector('english', b.content) @@ q.tsq, false) AS kw_text
FROM search.business_vectors b, q
WHERE (%(cat)s = '' OR b.meta->>'category_slug' = %(cat)s OR b.meta->>'category' ILIKE %(cat)s
                    OR b.meta->>'category_group' ILIKE %(cat)s)
"""


def score_all(what: str, category: str, wants_best: bool) -> list[dict]:
    # At a few thousand listings, scoring all of them is exact and takes milliseconds.
    vec = to_pgvector(embed([what])[0])
    with psycopg.connect(DB_URL, row_factory=dict_row) as conn:
        rows = conn.execute(SCORE_SQL, {"v": vec, "what": what, "cat": category.strip()}).fetchall()
    for r in rows:
        m = r["meta"]
        r["score"] = r["vec"] + 0.15 * r["kw_name"] + 0.05 * r["kw_text"]
        if wants_best and m.get("rating") and m.get("reviews", 0) >= 3:
            r["score"] += 0.02 * (m["rating"] - 3)          # 5 stars: +0.04, 2 stars: -0.02
        r["relevant"] = r["kw_name"] or r["kw_text"] or r["vec"] >= MIN_SCORE
    rows.sort(key=lambda r: r["score"], reverse=True)
    return rows


# ---------- 3/4. pick results, area first, then nearby ----------

def km(lat1, lng1, lat2, lng2) -> float:
    """Straight-line distance on the Earth's surface (haversine)."""
    p = math.pi / 180
    h = (math.sin((lat2 - lat1) * p / 2) ** 2
         + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin((lng2 - lng1) * p / 2) ** 2)
    return 12742 * math.asin(math.sqrt(h))


def distance_from(area: dict, meta: dict) -> float | None:
    if area.get("lat") is None:
        return None
    lat, lng = meta.get("lat"), meta.get("lng")
    if lat is None:  # no map pin: use the centre of the listing's own area
        centre = next((a for a in areas() if a["name"] == meta.get("area")), None)
        lat, lng = (centre["lat"], centre["lng"]) if centre else (None, None)
    return None if lat is None else km(area["lat"], area["lng"], lat, lng)


def pick(rows: list[dict], area: dict | None, limit: int) -> tuple[list[dict], str]:
    relevant = [r for r in rows if r["relevant"]]
    if not area:
        return relevant[:limit], "" if relevant else "No listing matches this well."

    name = area["name"].lower()
    here = [dict(r, where="in_area") for r in relevant if (r["meta"].get("area") or "").lower() == name]
    if len(here) >= limit:
        return here[:limit], ""

    nearby = []
    for r in relevant:
        if (r["meta"].get("area") or "").lower() == name:
            continue
        d = distance_from(area, r["meta"])
        nearby.append(dict(r, where="nearby", distance_km=None if d is None else round(d, 1)))
    # closest first; listings with no known location go last
    nearby.sort(key=lambda r: (r["distance_km"] is None, r["distance_km"] or 0, -r["score"]))
    extra = nearby[:limit - len(here)]
    out = here + extra

    if not out:
        note = "No listing matches this well."
    elif not here:
        first = extra[0]
        how_far = f", about {first['distance_km']:g} km away" if first["distance_km"] is not None else ""
        note = f"Nothing matching is listed in {area['name']}. The closest is in {first['meta'].get('area')}{how_far}."
    elif extra:
        note = f"Only {len(here)} matching in {area['name']}; the others are in nearby areas."
    else:
        note = ""
    return out, note


# ---------- the HTTP endpoints ----------

def check_key(key: str | None) -> None:
    if API_KEY and key != API_KEY:
        raise HTTPException(401, "bad or missing X-API-Key")


@app.get("/health")
def health():
    with psycopg.connect(DB_URL) as conn:
        n = conn.execute("SELECT count(*) FROM search.business_vectors").fetchone()[0]
    return {"ok": True, "model": MODEL, "businesses_indexed": n, "areas": len(areas()), "min_score": MIN_SCORE}


@app.get("/search")
def search(q: str = Query(..., min_length=2, max_length=300),
           area: str = "", category: str = "",
           limit: int = Query(5, ge=1, le=30),
           debug: bool = False,
           x_api_key: str | None = Header(None)):
    check_key(x_api_key)
    what, where = understand(q, area)
    rows = score_all(what, category, bool(WANTS_BEST.search(q)))
    picked, note = pick(rows, where, limit)

    results = []
    for r in picked:
        item = {**r["meta"], "score": round(r["score"], 3)}
        if "where" in r:
            item["where"] = r["where"]
        if "distance_km" in r:
            item["distance_km"] = r["distance_km"]
        if debug:
            item["debug"] = {"vec": round(r["vec"], 3), "kw_name": r["kw_name"], "kw_text": r["kw_text"]}
        results.append(item)
    return {"query": q, "understood": {"what": what, "area": where["name"] if where else None},
            "note": note, "results": results}
