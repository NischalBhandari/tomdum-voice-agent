# Tomdum call brief

Before Puja calls a business, she needs to know about it: is its page claimed, what's missing, how many reviews it has, and how it compares with similar businesses nearby. This small read-only API on the home server answers that from the site's Postgres database.

```
agent.py --outbound "Glow Salon"
        │  GET http://192.168.0.50:8101/brief?name=Glow Salon
        ▼
brief API (FastAPI, :8101) ──► Postgres (read-only user) ──► businesses, reviews, business_insights, categories, areas
        │
        ▼
{ "claimed": false, "missing": ["photos", "opening hours", ...],
  "reviews": {"count": 3, "rating": 4.5, "replied_by_owner": 0},
  "competition": {"same_category_same_area": {"listed": 8, "claimed": 3}},
  "talking_points": ["Glow Salon already has a free Tomdum page, but nobody has claimed it yet...", ...] }
```

## Why not the vector search?

They answer different questions. Search answers "which businesses match these words?", which is about meaning, so it uses vectors. A brief answers "tell me everything about this one business", which is a plain SQL lookup by id. Use the simplest tool that fits.

## Safe by design

- It uses the same `tomdum_search` database user as `vector-search`, which can only **read** the site's tables, so it cannot change a listing.
- It reads whole rows as JSON and finds fields by name. For example, any column with "photo" or "image" in its name counts as photos, and any with "hour" counts as opening hours. A new column in your Prisma schema won't break it.
- `talking_points` are worked out from the data, not written by an AI, so they are facts.

## Endpoints

| Endpoint | What it returns |
| --- | --- |
| `GET /brief?name=Glow Salon` (or `?name=<id>`) | The brief, or `candidates` if several businesses match |
| `GET /call-list?area=Baneshwor&category=salon&unclaimed=true&limit=20` | Listed businesses with a phone number, unclaimed first, then most reviewed |
| `GET /health` | Number of listed businesses |

## Setup on the server

It needs `vector-search`'s `01_setup.sql` to have been run already, because that created the read-only user.

```bash
# on the server, after you push from the laptop:
cd /var/www/tomdum-voice-agent && git pull
cd call-brief
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env && nano .env                   # same TOMDUM_SEARCH_DB line as ../vector-search/.env
.venv/bin/uvicorn brief_api:app --port 8101 &        # quick test
curl "http://localhost:8101/health"
curl "http://localhost:8101/call-list?limit=5"
curl "http://localhost:8101/brief?name=<a name from the list>"
kill %1
sudo cp tomdum-brief.service /etc/systemd/system/
sudo nano /etc/systemd/system/tomdum-brief.service   # set User= to your username
sudo systemctl daemon-reload && sudo systemctl enable --now tomdum-brief
```

If `ufw` is on: `sudo ufw allow from 192.168.0.0/24 to any port 8101`. Don't forward this port on your router. Set `BRIEF_API_KEY` in `.env` to require a key, and `TOMDUM_BRIEF_KEY` on the laptop to send it.

From the laptop browser, `http://192.168.0.50:8101/docs` lets you try it.

## Tested

I tested it against a mock copy of the schema (columns taken from `vector-search/index_listings.py`). It hasn't run against your real database yet. If `/brief` errors on the server, send me the error: it most likely means a column is named differently.
