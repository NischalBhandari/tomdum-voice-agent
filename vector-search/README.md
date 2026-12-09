# Tomdum vector search

Semantic ("meaning") search over Tomdum's business listings, running on the home
server (192.168.0.50) next to the site's Postgres. Anything on the LAN can ask it
questions: the voice agent today, the website or other tools later.

```
caller: "where can I buy a rug near the stupa?"
            │
            ▼
   search API (FastAPI, :8100) ──► Ollama bge-m3 turns the question into 1024 numbers
            │
            ▼
   Postgres + pgvector: "which business vectors are closest to these numbers?"
            │
            ▼
   Tibet Rug House (Carpets & Rugs, Boudha) score 0.71 ...
```

## How it works, in plain words

**Embeddings.** An embedding model reads a piece of text and outputs a list of
numbers (a *vector*). It is trained so that texts with similar meaning get
similar numbers. "handmade carpets in Boudha" and "rug shop near the stupa"
share almost no words, but their vectors point in nearly the same direction.

**Cosine distance.** To compare two vectors we measure the angle between them.
Small angle = similar meaning. pgvector writes this as `a <=> b`
(0 = same direction, 2 = opposite). The API reports `score = 1 - distance`, so
higher is better. Roughly: above 0.6 is a strong match, below 0.4 is weak
(this varies by model, so look at real results and pick your own cut-off).

**The index.** Comparing a question with every business is fine for a few
thousand rows, but an HNSW index makes it fast at any size. HNSW builds a graph
of "neighbouring" vectors and walks it, which is approximate but very close to
exact.

**What gets embedded.** Not the raw database row. `index_listings.py` builds one
short paragraph per business (`listing_text()`): name, category and group, area
and address, tags, service names, tagline, description and the AI review
summary. Phone numbers, URLs and opening-hours JSON are left out because they
add noise, not meaning. They are kept in `meta` and returned with results.
Run `python index_listings.py --show 5` to see exactly what the model reads.
Improving this paragraph is the single best way to improve search quality.

**Why bge-m3.** It is multilingual. Some listings have Nepali (Devanagari)
addresses, and callers will eventually speak Nepali. `nomic-embed-text` is
smaller and faster but English only. Whichever model you use, the listings and
the questions must use the **same** model.

**Keeping it in sync.** Every run hashes each business's paragraph. Unchanged
hash = skip. Only new or edited businesses go to the model, so running it every
5 minutes from cron costs almost nothing. Delisted or deleted businesses are
removed. Review counts and ratings are refreshed on every run.

**Safety for the live site.** Everything lives in a separate `search` schema
(pgvector itself is installed there too). Your Prisma schema and migrations never
see it, and the `tomdum_search` user can only *read* the site's tables.

## Files

| File | What it does |
|---|---|
| `01_setup.sql` | One-time: schema, pgvector, table, HNSW index, read-only role |
| `index_listings.py` | Embeds listings into `search.business_vectors` (run by cron) |
| `search_api.py` | `GET /search?q=...&area=...&category=...&limit=5` and `GET /health` |
| `common.py` | Settings from `.env`, the Ollama embed call |
| `tomdum-search.service` | systemd unit that keeps the API running |

## Setup on the server (about 20 minutes)

SSH into the server first: `ssh you@192.168.0.50`.

### 1. Check your Postgres version

```bash
psql -V            # e.g. "psql (PostgreSQL) 14.x" on Ubuntu 22.04
```
Use that major number (14, 16, ...) wherever you see `14` below.

### 2. Install pgvector

Ubuntu 22.04's own repos don't ship pgvector, so add the official PostgreSQL
apt repo (PGDG). This only adds packages; it does not upgrade Postgres to a
new major version.

```bash
sudo apt install -y postgresql-common
sudo /usr/share/postgresql-common/pgdg/apt.postgresql.org.sh   # press Enter to confirm
sudo apt install -y postgresql-14-pgvector
```

**Back up first** (takes seconds, and is always worth it before touching the DB):
```bash
sudo -u postgres pg_dump -Fc tomdum > ~/tomdum_before_vectors.dump
```

### 3. Install Ollama and the embedding model

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull bge-m3          # ~1.2 GB download, runs on CPU
curl http://localhost:11434/api/embed -d '{"model":"bge-m3","input":["hello Kathmandu"]}' | head -c 200
```
You should see `{"model":"bge-m3","embeddings":[[0.01...`. That list is a vector.

### 4. Copy this folder to the server and create the table

From the laptop (PowerShell, in the repo folder):
```powershell
scp -r vector-search you@192.168.0.50:/tmp/
```
On the server:
```bash
sudo mv /tmp/vector-search /opt/tomdum-search && sudo chown -R $USER /opt/tomdum-search
cd /opt/tomdum-search
nano 01_setup.sql                       # change 'change_me' to a real password
sudo -u postgres psql -d tomdum -f 01_setup.sql
```

### 5. Python environment and first index

```bash
sudo apt install -y python3-venv
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env && nano .env        # put the same password in TOMDUM_SEARCH_DB
.venv/bin/python index_listings.py --show 3    # look at what will be embedded
.venv/bin/python index_listings.py             # embeds everything (a few minutes for ~650 listings on CPU)
```
Peek at the result in psql:
```sql
SELECT meta->>'name', left(content, 60), search.vector_dims(embedding) FROM search.business_vectors LIMIT 3;
```

### 6. Run the API as a service

```bash
sudo cp tomdum-search.service /etc/systemd/system/
sudo nano /etc/systemd/system/tomdum-search.service   # set User= to your username
sudo systemctl daemon-reload && sudo systemctl enable --now tomdum-search
curl "http://localhost:8100/health"
curl "http://localhost:8100/search?q=where+can+I+buy+a+rug&limit=3"
```
If `ufw` is on, let only your LAN in: `sudo ufw allow from 192.168.0.0/24 to any port 8100`.
Do **not** forward port 8100 on your router. Set `SEARCH_API_KEY` in `.env` if you
want callers to need a key.

From the laptop browser, `http://192.168.0.50:8100/docs` shows an interactive page
where you can try searches.

### 7. Keep it in sync

```bash
crontab -e
```
add:
```
*/5 * * * * cd /opt/tomdum-search && .venv/bin/python index_listings.py >> sync.log 2>&1
```
New or edited listings are searchable within 5 minutes.

## Why a plain vector search isn't enough (and what search_api.py does about it)

The first version embedded the whole question. "best carpets in Baneshwor" became
one vector that mixed *carpets* with *Baneshwor*, and every Baneshwor listing
mentions Baneshwor. So a spa in Baneshwor looked about as close as a carpet shop
in Boudha, and the area won. The fix has four parts:

1. **Split WHAT from WHERE.** Area names are looked up in your `areas` table and
   removed from the question, along with filler like "can you tell me where I
   can find the best". Only the WHAT ("carpets") gets embedded. The area becomes
   a filter. `"understood"` in every response shows how the question was split.
2. **Hybrid search.** Vectors are good at meaning but can miss exact words, and
   keywords are the opposite. Each listing also gets a keyword check using
   Postgres full-text search with English stemming, so "carpets" matches
   "Carpet House". `score = vec + 0.15 if the word is in the name/category + 0.05
   if it's anywhere in the listing`.
3. **A relevance bar.** A listing only counts if it has a keyword hit or its
   vector similarity is at least `MIN_SCORE` (0.5 by default). Without this,
   vector search always returns *something*, even when nothing fits.
4. **Nearby fallback.** If the area has too few matches, the closest matching
   listings in other areas are added by map distance, using business map pins or
   area centres. `"note"` says so, e.g. *"Nothing matching is listed in Baneshwor.
   The closest is in Boudha, about 3.9 km away."* The phone agent reads that note,
   so it can be honest with callers.

**Tuning:** add `&debug=true` to a search to see `vec`, `kw_name` and `kw_text`
for each result. If good matches usually have `vec` above 0.55 and junk below
0.45, set `MIN_SCORE=0.5` in `.env` and restart the service.

## Using it from the voice agent

`laptop-voice-test/agent.py` now calls `http://192.168.0.50:8100` for
`search_businesses`, and falls back to `businesses.json` if the server can't be
reached. Override with `--search-url http://...`, or `--search-url ""` to force
the JSON file. If you set an API key, set `TOMDUM_SEARCH_KEY` on the laptop too.

## Things to try once it works

- Ask the same thing three ways ("dentist", "my tooth hurts", "दाँतको डाक्टर") and compare scores.
- Change `listing_text()`, run `index_listings.py --full`, and see if results improve.
- Next steps: blog posts in a second table the same way; hybrid search (combine
  this score with Postgres full-text keyword matches so exact names always win);
  give the website's own search box a "smart search" that calls this API.
