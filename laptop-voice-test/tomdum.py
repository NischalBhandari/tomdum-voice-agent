"""Everything Tomdum-specific: the knowledge base, the call brief, the tools the agent can use, and the prompts.

The rest of the agent (speech, LLM, call loop) doesn't know anything about Tomdum,
so the same loop could run a different business by swapping this file.
"""
import json
import os
import re
import time

try:
    import tomllib  # Python 3.11+
except ImportError:  # Ubuntu 22.04 has Python 3.10
    import tomli as tomllib
from pathlib import Path

import requests

HERE = Path(__file__).parent
BUSINESSES = json.loads((HERE / "businesses.json").read_text(encoding="utf-8"))
SCRIPT = tomllib.loads((HERE / "call_script.toml").read_text(encoding="utf-8"))

# Services on the home server. Empty = offline mode (businesses.json only).
SEARCH_URL = os.environ.get("TOMDUM_SEARCH_URL", "http://192.168.0.50:8100")
SEARCH_KEY = os.environ.get("TOMDUM_SEARCH_KEY", "")
BRIEF_URL = os.environ.get("TOMDUM_BRIEF_URL", "http://192.168.0.50:8101")
BRIEF_KEY = os.environ.get("TOMDUM_BRIEF_KEY", "")
# KMC business-rule answers (kmc_rag /ask on the .51 server, LAN only). Empty = tool says "ask the ward office".
KMC_URL = os.environ.get("TOMDUM_KMC_URL", "http://192.168.0.51:8766")
KMC_KEY = os.environ.get("TOMDUM_KMC_KEY", "")
KMC_TIMEOUT = float(os.environ.get("TOMDUM_KMC_TIMEOUT", "6"))

LINKS = {
    "add_listing": "https://tomdum.com/business",
    "claim_listing": "https://tomdum.com/business/claim",
    "write_review": "https://tomdum.com/review/new",
    "get_quotes": "https://tomdum.com/quotes",
    "their_page": None,  # filled in from the call brief
    "law_source": None,  # the law page behind the last kmc_rules answer
}

CURRENT_CALL = {}  # who we are talking to: business id/name/phone/url, set at the start of a call


# ---------- knowledge ----------

def knowledge() -> str:
    """knowledge/*.md, without the # notes-for-humans lines."""
    parts = []
    for f in sorted((HERE / "knowledge").glob("*.md")):
        lines = [l for l in f.read_text(encoding="utf-8").splitlines() if not l.startswith("# ")]
        parts.append("\n".join(lines).strip())
    return "\n\n".join(parts)


# ---------- call brief (what we know about one business) ----------

def _brief_from_json(name: str) -> dict | None:
    """Offline fallback: a thin brief from businesses.json."""
    for b in BUSINESSES:
        if name.lower() in b["name"].lower() or name == b.get("id"):
            missing = [] if b.get("description") else ["description"]
            pts = ([] if b["claimed"] else
                   [f"{b['name']} already has a free Tomdum page, but nobody has claimed it yet."])
            return {"id": b.get("id", b["name"]), "name": b["name"], "url": b["url"], "category": b["category"],
                    "area": b["area"], "claimed": b["claimed"], "verified": False, "phone": b.get("phone"),
                    "missing": missing, "reviews": {"count": b["reviews"]}, "talking_points": pts,
                    "source": "businesses.json (offline, few details)"}
    return None


def brief_from_admin(info: dict) -> dict:
    """A thin brief from the details the TomDum admin panel sends with a "Call with Pujan" request,
    used when the call-brief API can't be reached."""
    missing = [k for k, have in (("description", info.get("has_description")), ("photos", info.get("has_photos")),
                                 ("opening hours", info.get("has_hours"))) if have is False]
    pts = []
    if info.get("claimed") is False:
        pts.append(f"{info['name']} already has a free Tomdum page, but nobody has claimed it yet.")
    if missing:
        pts.append("Their page has no " + " or ".join(missing) + " yet.")
    return {"id": info.get("id"), "name": info["name"], "url": info.get("url"), "category": info.get("category"),
            "area": info.get("area"), "claimed": info.get("claimed"), "verified": info.get("verified"),
            "phone": info.get("phone"), "missing": missing, "reviews": {"count": info.get("reviews", 0)},
            "talking_points": pts, "source": "TomDum admin panel (call-brief API unreachable, few details)"}


def get_brief(name_or_id: str) -> dict:
    """Ask the server's brief API; fall back to businesses.json. Raises SystemExit if not found."""
    api_down = ""
    if BRIEF_URL:
        try:
            r = requests.get(f"{BRIEF_URL.rstrip('/')}/brief", params={"name": name_or_id}, timeout=8,
                             headers={"X-API-Key": BRIEF_KEY} if BRIEF_KEY else {})
            if r.status_code == 404:
                raise SystemExit(f"No business matching '{name_or_id}' on Tomdum.")
            r.raise_for_status()
            data = r.json()
            if "candidates" in data:
                lines = "\n".join(f"  {c['id']}  {c['name']} ({c['area']})" for c in data["candidates"])
                raise SystemExit(f"Several businesses match '{name_or_id}'. Use the exact name or the id:\n{lines}")
            data["source"] = "Tomdum database"
            return data
        except requests.RequestException as e:
            print(f"  [brief API unavailable ({e.__class__.__name__}), using businesses.json]")
            api_down = f" (the call-brief API at {BRIEF_URL} is not reachable: start it, see call-brief/README.md)"
    brief = _brief_from_json(name_or_id)
    if not brief:
        raise SystemExit(f"No business matching '{name_or_id}' in businesses.json{api_down}")
    return brief


def call_list(area: str = "", category: str = "", unclaimed: bool = False, limit: int = 20) -> list:
    r = requests.get(f"{BRIEF_URL.rstrip('/')}/call-list", timeout=8,
                     params={"area": area, "category": category, "unclaimed": unclaimed, "limit": limit},
                     headers={"X-API-Key": BRIEF_KEY} if BRIEF_KEY else {})
    r.raise_for_status()
    return r.json()["businesses"]


def brief_for_prompt(b: dict) -> str:
    """The part of the brief the LLM sees. Leaves out ids and raw numbers it doesn't need."""
    keep = {k: b.get(k) for k in ("name", "category", "area", "address", "claimed", "verified",
                                  "has", "missing", "reviews", "talking_points") if b.get(k) not in (None, [], {})}
    comp = (b.get("competition") or {}).get("same_category_same_area")
    if comp:
        keep["others_in_same_category_and_area"] = comp
    if (b.get("insights") or {}).get("summary"):
        keep["what_reviewers_say"] = b["insights"]["summary"]
    return json.dumps(keep, ensure_ascii=False, indent=1)


# ---------- do-not-call ----------

def read_jsonl(filename: str) -> list[dict]:
    path = HERE / filename
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def on_do_not_call(brief: dict) -> bool:
    for row in read_jsonl("do_not_call.jsonl"):
        if row.get("business_id") == brief.get("id") or row.get("business") == brief.get("name") \
                or (brief.get("phone") and row.get("phone") == brief.get("phone")):
            return True
    return False


# ---------- tools ----------

def append_jsonl(filename: str, record: dict) -> None:
    record = {"time": time.strftime("%Y-%m-%d %H:%M"), **record}
    with open(HERE / filename, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def search_businesses(query: str = "", area: str = "", **_) -> list | dict:
    """Ask the server's vector search first; fall back to keywords over businesses.json if it is unreachable."""
    if SEARCH_URL and len(query.strip()) >= 2:
        try:
            r = requests.get(f"{SEARCH_URL.rstrip('/')}/search", params={"q": query, "area": area, "limit": 5},
                             headers={"X-API-Key": SEARCH_KEY} if SEARCH_KEY else {}, timeout=5)
            r.raise_for_status()
            data = r.json()
            results = [{k: b[k] for k in ("name", "category", "area", "address", "reviews", "rating", "distance_km")
                        if b.get(k) is not None} for b in data["results"]]
            # the note says e.g. "Nothing matching is listed in Baneshwor. The closest is in Boudha..."
            return {"note": data["note"], "results": results} if data.get("note") else results
        except (requests.RequestException, KeyError, ValueError) as e:
            print(f"  [vector search unavailable ({e.__class__.__name__}), using businesses.json]")
    return keyword_search(query, area)


def keyword_search(query: str = "", area: str = "") -> list:
    words = [w for w in query.lower().split() if len(w) > 2]
    hits = []
    for b in BUSINESSES:
        text = f"{b['name']} {b['category']} {b['description']}".lower()
        if area and area.lower() not in b["area"].lower():
            continue
        score = sum(w.rstrip("s") in text for w in words) if words else 1
        if score:
            hits.append((score, b["reviews"], b))
    hits.sort(key=lambda h: (h[0], h[1]), reverse=True)
    return [{k: b[k] for k in ("name", "category", "area", "address", "reviews")} for _, _, b in hits[:5]]


def lookup_business(name: str, **_) -> dict:
    """Inbound: an owner says 'my shop X'. Find its page and talking points."""
    try:
        b = get_brief(name)
    except SystemExit as e:
        return {"found": False, "detail": str(e)}
    CURRENT_CALL.update(business_id=b.get("id"), business=b["name"], url=b.get("url"))
    return {"found": True, "brief": json.loads(brief_for_prompt(b))}


def save_business_details(business_name: str = "", is_new: bool = False, owner_name: str = "",
                          contact_role: str = "", phone: str = "", whatsapp: str = "", email: str = "",
                          category: str = "", area: str = "", address: str = "", opening_hours: str = "",
                          services: str = "", description: str = "", how_customers_find_them: str = "",
                          wants: str = "", notes: str = "", **_) -> dict:
    """Onboarding lead: everything the owner told us. The Tomdum team uses it to create or update the page."""
    record = {k: v for k, v in {
        "business_id": None if is_new else CURRENT_CALL.get("business_id"),
        "business_name": business_name or CURRENT_CALL.get("business"), "is_new": is_new,
        "owner_name": owner_name, "contact_role": contact_role, "phone": phone, "whatsapp": whatsapp,
        "email": email, "category": category, "area": area, "address": address, "opening_hours": opening_hours,
        "services": services, "description": description, "how_customers_find_them": how_customers_find_them,
        "wants": wants, "notes": notes}.items() if v not in ("", None)}
    record["is_new"] = is_new
    append_jsonl("onboarding_leads.jsonl", record)
    return {"saved": True, "next_step": "The Tomdum team updates or creates the page, and verifies new listings "
                                        "within 1 to 2 business days."}


def send_link(link: str, phone: str = "", **_) -> dict:
    if link == "their_page":
        url = CURRENT_CALL.get("url")
    elif link == "law_source":
        url = CURRENT_CALL.get("kmc_source")
        if not url:
            return {"error": "no law to send yet: answer with kmc_rules first"}
    else:
        url = LINKS.get(link)
    if not url:
        return {"error": f"unknown link {link}"}
    text = f"Tomdum: {url}"
    if link == "law_source":
        text = f"Tomdum: {CURRENT_CALL.get('kmc_law', 'KMC rule')} - {url} (general info, confirm at your ward office)"
    # Simulation: on the real phone this becomes an SMS sent through the Galaxy J2 over ADB.
    append_jsonl("sms_outbox.jsonl", {"to": phone or CURRENT_CALL.get("phone") or "(caller)", "text": text})
    return {"sent": True}


def ask_kmc(question: str, lang: str = "en") -> dict:
    """One KMC business-rule question -> a short answer from kmc_rag's /ask (in-force law, with warnings).
    Pure function (no call state), so the website brain can share it."""
    fallback = {"found": False, "say": "I can't check the KMC rules right now. Please ask your ward office."
                if lang != "ne" else "अहिले KMC का नियम हेर्न सकिनँ। कृपया आफ्नो वडा कार्यालयमा सोध्नुहोला।"}
    if not KMC_URL or len(question.strip()) < 2:
        return fallback
    try:
        r = requests.get(f"{KMC_URL.rstrip('/')}/ask", params={"q": question.strip()[:300], "lang": lang},
                         headers={"X-API-Key": KMC_KEY} if KMC_KEY else {}, timeout=KMC_TIMEOUT)
        r.raise_for_status()
        data = r.json()
    except (requests.RequestException, ValueError) as e:
        print(f"  [KMC rules unavailable ({e.__class__.__name__})]")
        return fallback
    keep = ("found", "say", "law", "provision", "key_number", "status", "warnings", "source_url")
    out = {k: data[k] for k in keep if data.get(k) not in (None, "", [])}
    if data.get("found"):
        # Search always returns its closest texts, even when none is about the question (the knowledge
        # base may not hold that law). Show the brain what they say so it can tell.
        out["sources"] = [{"law": x.get("law"), "provision": x.get("provision"), "excerpt": (x.get("excerpt") or "")[:160]}
                          for x in (data.get("sources") or [])[:3]]
        out["check"] = ("Use this only if a source is clearly about what was asked. If none is, say you could not "
                        "find the specific rule in the laws you have, and suggest the ward office or the office "
                        "that issues that licence.")
    return out


def kmc_rules(question: str, lang: str = "en", **_) -> dict:
    """Phone version: remembers the law's page so send_link('law_source') can text it."""
    out = ask_kmc(question, lang)
    if out.get("source_url"):
        CURRENT_CALL.update(kmc_source=out["source_url"], kmc_law=out.get("law", "KMC rule"))
        out["can_text_source"] = True
    out.pop("source_url", None)  # never read a web address aloud
    return out


def create_callback(reason: str, name: str = "", phone: str = "", when: str = "", **_) -> dict:
    append_jsonl("callbacks.jsonl", {"business_id": CURRENT_CALL.get("business_id"),
                                     "business": CURRENT_CALL.get("business"), "name": name,
                                     "phone": phone or CURRENT_CALL.get("phone"), "when": when, "reason": reason})
    return {"saved": True}


def mark_do_not_call(reason: str = "", **_) -> dict:
    append_jsonl("do_not_call.jsonl", {"business_id": CURRENT_CALL.get("business_id"),
                                       "business": CURRENT_CALL.get("business"),
                                       "phone": CURRENT_CALL.get("phone"), "reason": reason})
    return {"saved": True}


def _fn(name, description, properties=None, required=None):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties or {}, **({"required": required} if required else {})}}}


S = {"type": "string"}
TOOLS = [
    _fn("search_businesses", "Search Tomdum's listed Kathmandu businesses for a customer, by what they need.",
        {"query": {"type": "string", "description": "what the caller needs, in English, e.g. 'buy a handmade rug'"},
         "area": {"type": "string", "description": "area such as 'Boudha'"}}),
    _fn("lookup_business", "Find a caller's own business on Tomdum by its name, with what its page is missing.",
        {"name": S}, ["name"]),
    _fn("save_business_details",
        "Save what the owner told you about their business, so the Tomdum team can create or update their page. "
        "Call it whenever you have learned new details; fill only what they said.",
        {"business_name": S, "is_new": {"type": "boolean", "description": "true if the business is not on Tomdum yet"},
         "owner_name": S, "contact_role": {"type": "string", "description": "owner, manager, staff..."},
         "phone": S, "whatsapp": S, "email": S, "category": S, "area": S, "address": S,
         "opening_hours": S, "services": S, "description": S,
         "how_customers_find_them": {"type": "string", "description": "e.g. walk-in, Facebook, word of mouth"},
         "wants": {"type": "string", "description": "what they want next, e.g. claim page, add photos, callback"},
         "notes": S}),
    _fn("send_link", "Text the person a Tomdum link by SMS.",
        {"link": {"type": "string", "enum": list(LINKS)},
         "phone": {"type": "string", "description": "number to text; leave empty for the number we called"}},
        ["link"]),
    _fn("kmc_rules",
        "Look up the rules for opening or running a business in Kathmandu / Nepal in the official KMC and federal "
        "laws, e.g. a liquor shop or restaurant licence, registration or renewal, business tax, signboard size, "
        "footpath use. Returns a short answer with the law's name and any warning. General information only.",
        {"question": {"type": "string", "description": "the caller's question, in their own words"},
         "lang": {"type": "string", "enum": ["en", "ne"], "description": "language you are speaking"}},
        ["question"]),
    _fn("create_callback", "Save a request for a human from Tomdum to call back.",
        {"name": S, "phone": S, "when": {"type": "string", "description": "when to call, as they said it"},
         "reason": S}, ["reason"]),
    _fn("mark_do_not_call", "They asked not to be called again. Adds them to the do-not-call list.",
        {"reason": S}),
    _fn("end_call", "End the call after saying goodbye."),
]

TOOL_FUNCS = {"search_businesses": search_businesses, "lookup_business": lookup_business,
              "save_business_details": save_business_details, "send_link": send_link,
              "create_callback": create_callback, "mark_do_not_call": mark_do_not_call,
              "kmc_rules": kmc_rules}


def run_tool(name: str, args: dict):
    if name == "end_call":
        return {"ok": True}
    if name not in TOOL_FUNCS:
        return {"error": f"unknown tool {name}"}
    try:
        return TOOL_FUNCS[name](**args)
    except TypeError as e:  # the model left out a required detail
        return {"error": f"missing details: {e}"}


# ---------- saying and hearing the brand name ----------

def _variant_pattern(variants: list[str]) -> re.Pattern:
    """'tamdam' also matches 'Tam dam', 'TAM-DAM'; Devanagari variants match as written."""
    alts = []
    for v in sorted(set(variants), key=len, reverse=True):
        v = v.replace(" ", "").replace("-", "")
        if v.isascii():
            half = len(v) // 2  # allow a space or hyphen in the middle
            alts.append(r"(?<![A-Za-z])" + re.escape(v[:half]) + r"[\s-]?" + re.escape(v[half:]) + r"(?![A-Za-z])")
        else:
            alts.append(re.escape(v))
    return re.compile("(" + "|".join(alts) + ")", re.IGNORECASE)


PRON = SCRIPT.get("pronunciation", {})
BRAND = PRON.get("brand", "Tomdum")
_HEARD = _variant_pattern(PRON.get("heard_as", []) + [BRAND])
# the brand, plus a space when a Nepali suffix follows ("Tomdum को"), so the suffix can be joined back on
_BRAND_IN_TEXT = re.compile(re.escape(BRAND) + r"(\s(?=[\u0900-\u097F]))?", re.IGNORECASE)


def fix_heard(text: str) -> str:
    """Speech-to-text output: 'Hello Tamdam' -> 'Hello Tomdum'."""
    return _HEARD.sub(BRAND, text)


def to_devanagari(text: str) -> str:
    """The LLM sometimes slips a letter from a sister script into Nepali (Gurmukhi ਾ in 'भेट्टਾउन').
    Bengali, Gurmukhi, Gujarati, Oriya, Tamil, Telugu, Kannada and Malayalam are laid out like
    Devanagari, 128 code points apart, so each stray letter maps straight to its Devanagari twin."""
    return "".join(chr(0x0900 + (ord(c) & 0x7F)) if 0x0980 <= ord(c) <= 0x0D7F else c for c in text)


def for_voice(text: str, lang: str, spoken: str | None = None) -> str:
    """Just before speaking: swap 'Tomdum' for the spelling that makes the voice say 'tum-dum'.

    In Nepali the suffix is joined back on: 'Tomdum को' -> 'टम्डम्को'."""
    if lang == "ne":
        text = to_devanagari(text)
    spoken = spoken or PRON.get(lang) or BRAND
    joiner = "" if not spoken.isascii() else " "
    return _BRAND_IN_TEXT.sub(lambda m: spoken + (joiner if m.group(1) else ""), text)


# ---------- prompts ----------

RULES = """/no_think
How to talk on this phone call:
- You are {persona}, Tomdum's AI assistant. If asked, say honestly that you are an AI assistant.
- {style}
- Say one or two short sentences, then stop and let them talk. Ask one question at a time.
- Never repeat your greeting or introduce yourself again after the opening.
- No lists, markdown, emoji or web addresses. Offer to text links with send_link instead.
- Only state facts from the knowledge base, the call brief or tool results. Never invent prices, features,
  businesses or numbers. If you don't know, say so and offer a callback from the Tomdum team.
- Tool inputs (searches, saved details) should be in English, even when you speak Nepali.
- For questions about the rules for opening or running a business in Kathmandu or Nepal (licences such as a
  liquor shop, registration, business tax, signboards, footpaths...), call kmc_rules. If its sources are not
  clearly about what was asked, say you could not find that specific rule instead of using them. Say only the key number and the law's name in one or two sentences, pass on any warning (for
  example that a law was replaced), and always add that they should confirm at their ward office. This is
  general information, not legal advice. If it found nothing, say so and suggest the ward office. Offer to
  text the law's page with send_link "law_source".
- When the call is finished, say a short goodbye and call end_call."""


def lang_cfg(lang: str) -> dict:
    return SCRIPT[lang]


def system_prompt(kind: str, lang: str, brief: dict | None = None) -> str:
    cfg, persona = lang_cfg(lang), SCRIPT["persona"]["name"]
    parts = [RULES.format(persona=persona, style=cfg["style"].strip()),
             "KNOWLEDGE BASE (Tomdum facts):\n" + knowledge(),
             f"PITCH HOOK, the one idea to get across: {cfg['pitch_hook']}"]
    if kind == "outbound":
        parts.append(f"THIS CALL: you called {brief['name']}, listed on Tomdum. Steps:\n"
                     + "\n".join(SCRIPT["outbound"]["steps"]))
        examples = SCRIPT["outbound"].get(f"lines_{lang}") or []
        if examples:
            parts.append("EXAMPLE LINES (the tone to use; adapt them, don't read them word for word):\n"
                         + "\n".join("- " + l.replace("{business}", brief["name"]) for l in examples))
        parts.append("CALL BRIEF (what Tomdum knows about them):\n" + brief_for_prompt(brief))
    else:
        parts.append("THIS CALL: someone called Tomdum's number. You already greeted them. Steps:\n"
                     + "\n".join(SCRIPT["inbound"]["steps"]))
    return "\n\n".join(parts)


def opening_line(kind: str, lang: str, brief: dict | None = None) -> str:
    cfg = lang_cfg(lang)
    if kind == "inbound":
        return cfg["inbound_greeting"]
    if brief and brief.get("name"):
        return cfg["outbound_opening_named"].format(business=brief["name"])
    return cfg["outbound_opening_unnamed"]
