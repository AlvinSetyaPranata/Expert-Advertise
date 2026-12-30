"""Daily VPS-side FXStreet sentiment cache discovered through VIFX.

The result is an explainable headline heuristic for comparison/logging only.
It does not fetch MT5 data or control order execution.
"""
from __future__ import annotations

import json
import html as html_lib
import os
import re
import threading
import time
import urllib.parse
import urllib.error
import urllib.request
import urllib.robotparser
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser

VIFX_URL = os.environ.get(
    "NEWS_VIFX_URL", "https://vifx.co.id/analisa/analisa-teknikal"
)
REFRESH_SECONDS = 24 * 3600
MAX_ARTICLES = 3
MAX_AGE_DAYS = 7
_BULL = ("gold rises", "gold gains", "gold climbs", "gold advances", "dollar weakens",
         "dollar falls", "yields fall", "yields decline", "dovish", "rate cut",
         "safe haven", "geopolitical tension", "emas naik", "emas menguat",
         "dolar melemah", "imbal hasil turun")
_BEAR = ("gold falls", "gold drops", "gold slips", "gold declines", "strong dollar",
         "dollar strengthens", "dollar rises", "yields rise", "yields climb", "hawkish",
         "rate hike", "profit taking", "emas turun", "emas melemah", "dolar menguat",
         "imbal hasil naik")


class _Links(HTMLParser):
    def __init__(self):
        super().__init__(); self.links = []
    def handle_starttag(self, tag, attrs):
        if tag.lower() == "a":
            values = dict(attrs)
            href = values.get("href", "")
            if href: self.links.append(urllib.parse.urljoin(VIFX_URL, href))


def _fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "PatternBotNews/1.0"})
    with urllib.request.urlopen(req, timeout=20) as response:
        return response.read(2_000_000).decode("utf-8", "replace")


def _robots_allowed(url: str) -> bool:
    p = urllib.parse.urlsplit(url)
    robots = f"{p.scheme}://{p.netloc}/robots.txt"
    parser = urllib.robotparser.RobotFileParser()
    parser.set_url(robots)
    try:
        parser.parse(_fetch(robots).splitlines())
        return parser.can_fetch("PatternBotNews/1.0", url)
    except urllib.error.HTTPError as exc:
        # RFC 9309: a 4xx robots response means the file is unavailable; a
        # crawler may access the resource. Authentication/authorization errors
        # are treated conservatively as a deny. Server/network errors fail closed.
        if exc.code in (404, 410):
            return True
        return False
    except Exception:
        return False


def _articles(html: str) -> list[dict]:
    parser = _Links(); parser.feed(html)
    # VIFX's daily article writes its FXStreet source URL as plain text, not an
    # anchor. Keep both linked URLs and literal URLs from article text.
    decoded = html_lib.unescape(html)
    plain = re.findall(
        r"https?://(?:[\w-]+\.)*(?:fxstreet\.com|fxstreet-id\.com)/news/[^\s<>\"']+",
        decoded, flags=re.I,
    )
    out, seen = [], set()
    for url in [*parser.links, *plain]:
        url = url.rstrip(".,;:)]}")
        p = urllib.parse.urlsplit(url)
        host = (p.hostname or "").lower()
        if (host not in ("fxstreet.com", "www.fxstreet.com", "fxstreet-id.com",
                         "www.fxstreet-id.com") or "/news/" not in p.path.lower()
                or url in seen):
            continue
        seen.add(url); out.append(url)
        if len(out) >= 30: break
    return out


def _daily_suggestion_url(html: str) -> str | None:
    """Find the newest XAUUSD daily-suggestion article linked by VIFX."""
    matches = []
    for href, label in re.findall(
        r"<a\b[^>]*\bhref=[\"']([^\"']+)[\"'][^>]*>(.*?)</a>",
        html, flags=re.I | re.S,
    ):
        text = re.sub(r"<[^>]+>", " ", html_lib.unescape(label))
        normalized = re.sub(r"\s+", " ", text).casefold()
        if "daily market suggestion" in normalized and "xauusd" in normalized:
            matches.append(urllib.parse.urljoin(VIFX_URL, html_lib.unescape(href)))
    return matches[0] if matches else None


def _jsonld_article(html: str) -> dict:
    for raw in re.findall(r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
                          html, flags=re.I | re.S):
        try: data = json.loads(raw.strip())
        except ValueError: continue
        items = data if isinstance(data, list) else [data]
        for item in items:
            if isinstance(item, dict) and isinstance(item.get("@graph"), list):
                items.extend(item["@graph"])
            if isinstance(item, dict) and ("NewsArticle" in str(item.get("@type", ""))
                                           or "Article" in str(item.get("@type", ""))):
                return item
    return {}


def _score(title: str, description: str) -> tuple[str, int, int]:
    t, d = title.casefold(), description.casefold()
    bull = 2 * sum(x in t for x in _BULL) + sum(x in d for x in _BULL)
    bear = 2 * sum(x in t for x in _BEAR) + sum(x in d for x in _BEAR)
    return ("BULLISH" if bull > bear else "BEARISH" if bear > bull else
            "MIXED" if bull else "NEUTRAL", bull, bear)


def fetch_daily() -> dict:
    now = datetime.now(timezone.utc)
    base = {"available": False, "source": "FXStreet (cited by VIFX)",
            "fetched_utc": now.strftime("%Y-%m-%d %H:%M UTC"), "bias": "UNAVAILABLE",
            "score": 0.0, "articles": [], "note": "daily VPS refresh"}
    try:
        if not _robots_allowed(VIFX_URL):
            raise RuntimeError("VIFX robots policy disallows fetch")
        listing_html = _fetch(VIFX_URL)
        pages = [listing_html]
        daily_url = _daily_suggestion_url(listing_html)
        if daily_url and daily_url != VIFX_URL:
            pages.insert(0, _fetch(daily_url))
        candidates = []
        seen_urls = set()
        for page_html in pages:
            for link in _articles(page_html):
                if link not in seen_urls:
                    seen_urls.add(link)
                    candidates.append(link)
        candidates = candidates[:30]
        found = []
        for url in candidates:
            if not _robots_allowed(url): continue
            article = _jsonld_article(_fetch(url))
            published_raw = str(article.get("datePublished", ""))
            published_raw = published_raw.replace("Z", "+00:00")
            try: published = datetime.fromisoformat(published_raw)
            except ValueError: continue
            if published.tzinfo is None: published = published.replace(tzinfo=timezone.utc)
            age = (now - published.astimezone(timezone.utc)).total_seconds()
            if age < 0 or age > MAX_AGE_DAYS * 86400: continue
            title = str(article.get("headline", "")).strip()
            body = str(article.get("description", "") or article.get("articleBody", ""))[:1200]
            if not title: continue
            bias, bull, bear = _score(title, body)
            found.append({"title": title, "published": published.isoformat(), "bias": bias,
                          "bull": bull, "bear": bear, "url": url})
            if len(found) >= MAX_ARTICLES: break
        directions = {a["bias"] for a in found if a["bias"] in ("BULLISH", "BEARISH")}
        bias = (next(iter(directions)) if len(directions) == 1 else
                "MIXED" if directions else "NO_CLEAR_BIAS")
        score = (0.35 if bias == "BULLISH" else -0.35 if bias == "BEARISH" else 0.0)
        base.update(available=bool(found), bias=bias, score=score, articles=found,
                    note=("headline/description keyword heuristic; context only" if found
                          else "no linked FXStreet article with readable recent publication metadata"))
    except Exception as exc:
        detail = str(exc).strip()
        suffix = f": {detail[:240]}" if detail else ""
        base["note"] = f"VIFX/FXStreet fetch unavailable ({type(exc).__name__}){suffix}"
    return base


class DailySentiment:
    def __init__(self):
        self.lock = threading.Lock()
        self.value = {"available": False, "bias": "UNAVAILABLE", "score": 0.0,
                      "articles": [], "source": "FXStreet (cited by VIFX)"}
        self.next_refresh = 0.0
        self.thread = threading.Thread(target=self._run, daemon=True,
                                       name="vps-daily-news-sentiment")
        self.thread.start()

    def get(self) -> dict:
        with self.lock: return dict(self.value)

    def _run(self):
        while True:
            if time.monotonic() >= self.next_refresh:
                result = fetch_daily()
                with self.lock: self.value = result
                delay = REFRESH_SECONDS
                if (not result.get("available")
                        and "fetch unavailable" in str(result.get("note", ""))):
                    delay = 15 * 60
                self.next_refresh = time.monotonic() + delay
                print(f"NEWS_SENTIMENT_DAILY {result.get('bias')} "
                      f"available={result.get('available')} note={result.get('note', '')}",
                      flush=True)
            time.sleep(30)


def decision(snapshot: dict, sentiment: dict) -> dict:
    technical = snapshot.get("technical") or {}
    if "tech_score" in technical:
        tech = max(-1.0, min(1.0, float(technical["tech_score"])))
    else:
        ps = [float(technical[k]) for k in ("M30", "H1", "D1")
              if k in technical and abs(float(technical[k]) - 0.5) > 1e-9]
        tech = max(-1.0, min(1.0, (sum(ps) / len(ps) - 0.5) * 2)) if ps else 0.0
    news = float(sentiment.get("score", 0.0)) if sentiment.get("available") else 0.0
    combined = max(-1.0, min(1.0, (1.5 * tech + news) / 2.5))
    hint = "BUY" if combined > 0.10 else "SELL" if combined < -0.10 else "NONE"
    return {"schema": "phase_e_decision_v2", "in_response_to": int(snapshot["sequence"]),
            "bar_epoch": int(snapshot["bar_epoch"]), "direction": hint, "action_hint": hint,
            "confidence": 0.60 if sentiment.get("available") else 0.50,
            "tech_score": round(tech, 6), "news_score": round(news, 6),
            "combined_score": round(combined, 6), "weights": {"tech": 1.5, "news": 1.0,
            "profile": "normal"}, "near_high_impact": False,
            "news_events": len(sentiment.get("articles", [])),
            "rationale": f"daily FXStreet sentiment {sentiment.get('bias', 'UNAVAILABLE')} via VIFX; "
                         "comparison hint only", "model": "vps-fxstreet-keyword-v1+frozen-patternbot",
            "prompt_version": "daily_headline_v1", "created_epoch": int(time.time())}
