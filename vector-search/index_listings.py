"""
Embed every listed Tomdum business into search.business_vectors.

    python index_listings.py            # sync: only new or changed businesses
    python index_listings.py --full     # re-embed everything (after changing model or text recipe)
    python index_listings.py --show 5   # print the text we would embed for 5 businesses, then stop

Safe to run every few minutes from cron. It only READS your site's tables and
only WRITES to the search schema.

How it decides what to do:
  1. Pull each listed business with its category, area, tags, services and AI summary.
  2. Build one paragraph of text per business (listing_text below).
  3. Hash that text. Same hash as last time -> nothing changed -> skip.
  4. Embed the changed ones in batches and upsert them.
  5. Delete vectors for businesses that were deleted or delisted.
"""
import argparse
import hashlib
import json
import sys
import time

import psycopg
from psycopg.rows import dict_row

from common import DB_URL, MODEL, SITE_URL, embed, to_pgvector

# Prisma keeps camelCase column names, so they need "double quotes" in SQL.
LISTINGS_SQL = """
SELECT b.id, b.slug, b.name, b.description, b.address, b.phone, b.whatsapp, b.website,
       b.tags, b.services, b."isOnline" AS is_online, b."isVerified" AS verified,
       b."isClaimed" AS claimed, b.lat, b.lng,
       c.name AS category, c.slug AS category_slug, pc.name AS category_group,
       a.name AS area,
       i.summary AS ai_summary, i.tagline,
       (SELECT count(*) FROM reviews r WHERE r."businessId" = b.id)
     + (SELECT count(*) FROM external_reviews e WHERE e."businessId" = b.id) AS reviews,
       (SELECT round(avg(x.rating)::numeric, 1) FROM (
            SELECT rating::float AS rating FROM reviews WHERE "businessId" = b.id
            UNION ALL
            SELECT rating FROM external_reviews WHERE "businessId" = b.id AND rating IS NOT NULL) x
       ) AS rating
FROM businesses b
JOIN categories c  ON c.id = b."categoryId"
LEFT JOIN categories pc ON pc.id = c."parentId"
JOIN areas a       ON a.id = b."areaId"
LEFT JOIN business_insights i ON i."businessId" = b.id
WHERE b."isListed" = true
"""


def listing_text(b: dict) -> str:
    """The 'recipe' for what a business means. This is what the model reads.

    Put in words a caller might use. Leave out noise (URLs, phone numbers,
    opening-hour JSON), because noise blurs the meaning.
    """
    lines = [b["name"]]
    cat = b["category"] + (f" ({b['category_group']})" if b["category_group"] else "")
    lines.append(f"Category: {cat}")
    where = "online only" if b["is_online"] else ", ".join(x for x in (b["address"], b["area"], "Kathmandu") if x)
    lines.append(f"Location: {where}")
    if b["tags"]:
        lines.append("Offers: " + ", ".join(b["tags"]))
    services = b["services"] if isinstance(b["services"], list) else []
    names = [s.get("name") for s in services if isinstance(s, dict) and s.get("name")]
    if names:
        lines.append("Services: " + ", ".join(names[:20]))
    for field in ("tagline", "description", "ai_summary"):
        if b[field]:
            lines.append(b[field].strip()[:800])
    return "\n".join(lines)


def listing_meta(b: dict) -> dict:
    """What the search API returns to callers (the agent, the site, anything)."""
    return {
        "id": b["id"], "name": b["name"], "url": f"{SITE_URL}/b/{b['slug']}",
        "category": b["category"], "category_slug": b["category_slug"], "category_group": b["category_group"],
        "area": b["area"], "address": b["address"], "phone": b["phone"] or b["whatsapp"],
        "online_only": b["is_online"], "verified": b["verified"], "claimed": b["claimed"],
        "reviews": int(b["reviews"] or 0), "rating": float(b["rating"]) if b["rating"] is not None else None,
        "lat": b["lat"], "lng": b["lng"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--full", action="store_true", help="re-embed everything")
    p.add_argument("--show", type=int, metavar="N", help="print the embedding text of N businesses and exit")
    p.add_argument("--batch", type=int, default=16, help="texts per Ollama call (default 16)")
    args = p.parse_args()

    started = time.time()
    with psycopg.connect(DB_URL, row_factory=dict_row) as conn:
        rows = conn.execute(LISTINGS_SQL).fetchall()
        if args.show:
            for b in rows[:args.show]:
                print(listing_text(b), "\n" + "-" * 60)
            return

        known = {} if args.full else {
            r["business_id"]: r["content_hash"]
            for r in conn.execute("SELECT business_id, content_hash FROM search.business_vectors")}

        todo = []
        for b in rows:
            text = listing_text(b)
            digest = hashlib.sha256(f"{MODEL}\n{text}".encode()).hexdigest()
            if known.get(b["id"]) != digest:
                todo.append((b, text, digest))

        for i in range(0, len(todo), args.batch):
            chunk = todo[i:i + args.batch]
            vectors = embed([text for _, text, _ in chunk])
            with conn.transaction():
                for (b, text, digest), vec in zip(chunk, vectors):
                    conn.execute("""
                        INSERT INTO search.business_vectors (business_id, content, content_hash, meta, embedding, indexed_at)
                        VALUES (%s, %s, %s, %s, %s::search.vector, now())
                        ON CONFLICT (business_id) DO UPDATE SET
                            content = EXCLUDED.content, content_hash = EXCLUDED.content_hash,
                            meta = EXCLUDED.meta, embedding = EXCLUDED.embedding, indexed_at = now()
                    """, (b["id"], text, digest, json.dumps(listing_meta(b)), to_pgvector(vec)))
            print(f"  embedded {min(i + args.batch, len(todo))}/{len(todo)}", file=sys.stderr)

        # Meta (reviews, rating, phone) can change without the text changing; refresh it cheaply.
        with conn.transaction():
            for b in rows:
                conn.execute("UPDATE search.business_vectors SET meta = %s WHERE business_id = %s AND meta <> %s::jsonb",
                             (json.dumps(listing_meta(b)), b["id"], json.dumps(listing_meta(b))))

        live = [b["id"] for b in rows]
        removed = conn.execute("DELETE FROM search.business_vectors WHERE NOT (business_id = ANY(%s))", (live,)).rowcount
        conn.commit()

    print(f"{len(rows)} listed, {len(todo)} embedded, {removed} removed, {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
