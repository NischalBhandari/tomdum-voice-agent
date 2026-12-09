"""
Tomdum call brief API: everything the phone agent should know about ONE business before calling it.

    uvicorn brief_api:app --host 0.0.0.0 --port 8101

    GET /brief?id=<business id>          the brief for one business
    GET /brief?name=hamro jhola          same, found by name or id (returns candidates if several match)
    GET /call-list?area=Baneshwor&category=salon&unclaimed=true&limit=20
                                         businesses worth calling, with phone numbers
    GET /health

Why a separate service from the search API: search answers "which businesses match these
words?" (meaning, vectors). A brief answers "tell me everything about THIS business",
which is a plain lookup by id in SQL. Different questions, different tools.

It only READS the site's tables (same read-only tomdum_search role as vector-search),
so it can never change a listing.

It is written to survive schema changes: it reads whole rows as JSON (to_jsonb) and
looks for fields by name (anything with "photo"/"image" counts as photos, anything with
"hour" as opening hours), so a new Prisma column never breaks it.
"""
import os
import re
from pathlib import Path

import psycopg
from fastapi import FastAPI, Header, HTTPException, Query
from psycopg.rows import dict_row

HERE = Path(__file__).parent


def load_env(path: Path = HERE / ".env") -> None:
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


load_env()
DB_URL = os.environ.get("TOMDUM_SEARCH_DB", "postgresql://tomdum_search@localhost:5432/tomdum")
SITE_URL = os.environ.get("SITE_URL", "https://tomdum.com").rstrip("/")
API_KEY = os.environ.get("BRIEF_API_KEY", "")

app = FastAPI(title="Tomdum call brief")

# Whole rows as JSON, so we don't depend on exact column names beyond the ones the indexer already uses.
BUSINESS_SQL = """
SELECT to_jsonb(b) AS b, c.name AS category, c.slug AS category_slug, pc.name AS category_group,
       a.name AS area, to_jsonb(i) AS insights
FROM businesses b
JOIN categories c ON c.id = b."categoryId"
LEFT JOIN categories pc ON pc.id = c."parentId"
JOIN areas a ON a.id = b."areaId"
LEFT JOIN business_insights i ON i."businessId" = b.id
WHERE {where}
"""

REVIEWS_SQL = """
SELECT 'tomdum' AS source, to_jsonb(r) AS r FROM reviews r WHERE r."businessId" = %(id)s
UNION ALL
SELECT 'external' AS source, to_jsonb(e) AS r FROM external_reviews e WHERE e."businessId" = %(id)s
"""

# Other listed businesses in the same category: how many, how many claimed, how they rate.
PEERS_SQL = """
SELECT b.id, b.name, b."isClaimed" AS claimed, b."isVerified" AS verified, a.name AS area,
       (SELECT count(*) FROM reviews r WHERE r."businessId" = b.id)
     + (SELECT count(*) FROM external_reviews e WHERE e."businessId" = b.id) AS reviews,
       (SELECT round(avg(x.rating)::numeric, 1) FROM (
            SELECT rating::float AS rating FROM reviews WHERE "businessId" = b.id
            UNION ALL
            SELECT rating FROM external_reviews WHERE "businessId" = b.id AND rating IS NOT NULL) x) AS rating
FROM businesses b JOIN areas a ON a.id = b."areaId"
WHERE b."isListed" = true AND b."categoryId" = %(cat)s AND b.id <> %(id)s
"""


def check_key(key: str | None) -> None:
    if API_KEY and key != API_KEY:
        raise HTTPException(401, "bad or missing X-API-Key")


def filled(value) -> bool:
    """True if a field actually has content ('' / [] / {} / null count as empty)."""
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, dict)):
        return len(value) > 0
    return True


def find_fields(row: dict, pattern: str) -> dict:
    rx = re.compile(pattern, re.I)
    return {k: v for k, v in row.items() if rx.search(k)}


def profile_gaps(b: dict) -> tuple[list[str], list[str]]:
    """Which parts of the page are filled in and which are missing."""
    checks = {
        "description": filled(b.get("description")),
        "phone number": filled(b.get("phone")),
        "WhatsApp number": filled(b.get("whatsapp")),
        "website or social page": filled(b.get("website")),
        "email": any(filled(v) for v in find_fields(b, r"email").values()),
        "opening hours": any(filled(v) for v in find_fields(b, r"hour").values()),
        "photos": any(filled(v) for v in find_fields(b, r"photo|image|gallery|cover|logo").values()),
        "services list": filled(b.get("services")) or filled(b.get("tags")),
        "map pin": b.get("lat") is not None and b.get("lng") is not None,
    }
    if b.get("isOnline"):
        checks.pop("map pin")
    have = [k for k, ok in checks.items() if ok]
    missing = [k for k, ok in checks.items() if not ok]
    return have, missing


def review_stats(rows: list[dict]) -> dict:
    ratings, latest, own, replied = [], None, 0, 0
    for row in rows:
        r = row["r"]
        if r.get("rating") is not None:
            ratings.append(float(r["rating"]))
        when = r.get("createdAt") or r.get("date") or r.get("publishedAt")
        if when and (latest is None or str(when) > latest):
            latest = str(when)
        if row["source"] == "tomdum":
            own += 1
            if any(filled(v) for v in find_fields(r, r"reply|response").values()):
                replied += 1
    stats = {"count": len(rows), "on_tomdum": own,
             "rating": round(sum(ratings) / len(ratings), 1) if ratings else None,
             "latest": latest[:10] if latest else None}
    if own:
        stats["replied_by_owner"] = replied
    return stats


def insight_numbers(insights: dict | None) -> dict:
    """Numbers from business_insights such as views (whatever numeric columns exist), plus the AI summary."""
    if not insights:
        return {}
    out = {k: v for k, v in insights.items()
           if isinstance(v, (int, float)) and not isinstance(v, bool) and not k.lower().endswith("id")}
    for k in ("summary", "tagline"):
        if filled(insights.get(k)):
            out[k] = insights[k][:400]
    return out


def competition(conn, b: dict, area: str) -> dict:
    peers = conn.execute(PEERS_SQL, {"cat": b["categoryId"], "id": b["id"]}).fetchall()
    same_area = [p for p in peers if p["area"] == area]

    def summary(group):
        return {"listed": len(group), "claimed": sum(p["claimed"] for p in group),
                "verified": sum(p["verified"] for p in group)}

    rated = [p for p in same_area if p["reviews"]]
    rated.sort(key=lambda p: (p["reviews"], p["rating"] or 0), reverse=True)
    return {"same_category_same_area": summary(same_area),
            "same_category_valley": summary(peers),
            "most_reviewed_nearby": [{"name": p["name"], "reviews": int(p["reviews"]),
                                      "rating": float(p["rating"]) if p["rating"] is not None else None,
                                      "claimed": p["claimed"]} for p in rated[:3]]}


def talking_points(brief: dict) -> list[str]:
    """Plain sentences the agent can use. Facts only, worked out from the data above."""
    pts = []
    name, cat, area = brief["name"], brief["category"], brief["area"]
    if not brief["claimed"]:
        pts.append(f"{name} already has a free Tomdum page, but nobody has claimed it yet, "
                   "so the owner can't update it or reply to reviews.")
    elif not brief["verified"]:
        pts.append(f"{name} has claimed its page but is not verified yet, so it has no blue check badge.")
    if brief["missing"]:
        pts.append("The page is missing: " + ", ".join(brief["missing"]) + ".")
    r = brief["reviews"]
    if r["count"]:
        rating = f", average {r['rating']} stars" if r["rating"] else ""
        pts.append(f"It has {r['count']} review{'s' if r['count'] != 1 else ''}{rating}.")
        if r.get("on_tomdum") and r.get("replied_by_owner") == 0:
            pts.append("None of its reviews on Tomdum have an owner reply yet.")
    else:
        pts.append("It has no reviews yet; the free QR code helps customers leave one.")
    views = {k: v for k, v in brief["insights"].items() if "view" in k.lower()}
    for k, v in views.items():
        label = re.sub(r"(?<!^)([A-Z])", r" \1", k).replace("_", " ").lower()  # viewCount -> view count
        pts.append(f"Tomdum page {label}: {v}.")
    c = brief["competition"]["same_category_same_area"]
    if c["listed"]:
        pts.append(f"There are {c['listed']} other {cat} businesses listed in {area}; "
                   f"{c['claimed']} of them {'has' if c['claimed'] == 1 else 'have'} claimed their page.")
    return pts


def build_brief(conn, row: dict) -> dict:
    b = row["b"]
    have, missing = profile_gaps(b)
    reviews = review_stats(conn.execute(REVIEWS_SQL, {"id": b["id"]}).fetchall())
    brief = {
        "id": b["id"], "name": b["name"], "url": f"{SITE_URL}/b/{b.get('slug')}",
        "category": row["category"], "category_group": row["category_group"], "area": row["area"],
        "address": b.get("address"), "phone": b.get("phone") or b.get("whatsapp"),
        "listed": b.get("isListed"), "claimed": bool(b.get("isClaimed")), "verified": bool(b.get("isVerified")),
        "online_only": bool(b.get("isOnline")),
        "has": have, "missing": missing, "reviews": reviews,
        "insights": insight_numbers(row["insights"]),
        "competition": competition(conn, b, row["area"]),
    }
    brief["talking_points"] = talking_points(brief)
    return brief


@app.get("/health")
def health():
    with psycopg.connect(DB_URL) as conn:
        n = conn.execute('SELECT count(*) FROM businesses WHERE "isListed" = true').fetchone()[0]
    return {"ok": True, "listed_businesses": n}


@app.get("/brief")
def brief(id: str = "", name: str = "", x_api_key: str | None = Header(None)):
    check_key(x_api_key)
    if not id and len(name.strip()) < 2:
        raise HTTPException(400, "give id= or name=")
    with psycopg.connect(DB_URL, row_factory=dict_row) as conn:
        if id:
            rows = conn.execute(BUSINESS_SQL.format(where="b.id = %(v)s"), {"v": id}).fetchall()
        else:
            # name= also accepts an id, so callers can pass whatever they have
            rows = conn.execute(BUSINESS_SQL.format(
                where="(b.id = %(id)s OR b.name ILIKE %(v)s) ORDER BY b.id = %(id)s DESC, length(b.name) LIMIT 5"),
                {"id": name.strip(), "v": f"%{name.strip()}%"}).fetchall()
            if rows and rows[0]["b"]["id"] == name.strip():
                rows = rows[:1]
            exact = [r for r in rows if r["b"]["name"].lower() == name.strip().lower()]
            rows = exact or rows
        if not rows:
            raise HTTPException(404, "no such business")
        if len(rows) > 1:
            return {"candidates": [{"id": r["b"]["id"], "name": r["b"]["name"], "area": r["area"]} for r in rows]}
        return build_brief(conn, rows[0])


@app.get("/call-list")
def call_list(area: str = "", category: str = "", unclaimed: bool = False,
              limit: int = Query(20, ge=1, le=200), x_api_key: str | None = Header(None)):
    """Listed businesses that have a phone number, unclaimed first, then the most reviewed."""
    check_key(x_api_key)
    sql = """
    SELECT b.id, b.name, coalesce(nullif(b.phone, ''), b.whatsapp) AS phone, a.name AS area, c.name AS category,
           b."isClaimed" AS claimed,
           (SELECT count(*) FROM reviews r WHERE r."businessId" = b.id)
         + (SELECT count(*) FROM external_reviews e WHERE e."businessId" = b.id) AS reviews
    FROM businesses b JOIN areas a ON a.id = b."areaId" JOIN categories c ON c.id = b."categoryId"
    LEFT JOIN categories pc ON pc.id = c."parentId"
    WHERE b."isListed" = true AND coalesce(nullif(b.phone, ''), b.whatsapp) IS NOT NULL
      AND (%(area)s = '' OR a.name ILIKE %(area)s)
      AND (%(cat)s = '' OR c.name ILIKE %(cat)s OR c.slug = %(cat)s OR pc.name ILIKE %(cat)s)
      AND (NOT %(unclaimed)s OR b."isClaimed" = false)
    ORDER BY b."isClaimed", reviews DESC, b.name
    LIMIT %(limit)s
    """
    with psycopg.connect(DB_URL, row_factory=dict_row) as conn:
        rows = conn.execute(sql, {"area": area.strip(), "cat": category.strip(),
                                  "unclaimed": unclaimed, "limit": limit}).fetchall()
    return {"businesses": [dict(r, reviews=int(r["reviews"])) for r in rows]}
