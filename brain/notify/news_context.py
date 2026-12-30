"""Read the VPS-owned daily FXStreet sentiment cache for notification context."""
from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from urllib.parse import urlparse
import urllib.request

CACHE_TTL_SECONDS = 900
MAX_ARTICLES = 3
MAX_AGE_DAYS = 7

_CACHE: dict[str, tuple[float, dict]] = {}

def _failure(message: str) -> dict:
    return {
        "available": False,
        "source": "FXStreet (via VIFX)",
        "fetched_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "bias": "UNAVAILABLE",
        "articles": [],
        "note": message,
    }


def fetch_news_context(symbol: str = "XAUUSD", *, force: bool = False) -> dict:
    """Read the VPS-owned daily news cache; never fetch publisher pages on the PC."""
    symbol = str(symbol or "XAUUSD").upper()
    now_mono = time.monotonic()
    cached = _CACHE.get(symbol)
    if not force and cached and now_mono - cached[0] < CACHE_TTL_SECONDS:
        return cached[1]

    try:
        url = os.environ.get("NEWS_SENTIMENT_URL", "").strip()
        if not url:
            notify_url = os.environ.get("WA_WEBHOOK_URL", "").strip()
            if notify_url.endswith("/notify"):
                url = notify_url[:-len("/notify")] + "/sentiment"
        token = (os.environ.get("NEWS_SENTIMENT_TOKEN")
                 or os.environ.get("WA_WEBHOOK_TOKEN", "")).strip()
        if not url or not token:
            raise RuntimeError("NEWS_SENTIMENT_URL and gateway token are required")
        request = urllib.request.Request(url, headers={
            "Authorization": f"Bearer {token}", "Accept": "application/json"})
        with urllib.request.urlopen(request, timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))
        articles = [{"title": item.get("title", ""),
                     "published": item.get("published", "?"),
                     "sentiment": item.get("bias", "NEUTRAL"),
                     "bull_score": item.get("bull", 0),
                     "bear_score": item.get("bear", 0),
                     "url": item.get("url", "")}
                    for item in payload.get("articles", [])[:MAX_ARTICLES]]
        result = {"available": bool(payload.get("available")),
                  "source": payload.get("source", "FXStreet (cited by VIFX)"),
                  "fetched_utc": payload.get("fetched_utc", "unknown"),
                  "bias": payload.get("bias", "UNAVAILABLE"),
                  "articles": articles, "note": payload.get("note", "VPS daily cache")}
    except Exception as exc:
        result = _failure(f"VPS sentiment unavailable ({type(exc).__name__})")

    _CACHE[symbol] = (now_mono, result)
    return result


def format_news_context(context: dict, technical_bias: str | None = None) -> list[str]:
    """Format a compact, source-stamped, non-voting news context block."""
    if not context.get("available"):
        return [f"- Berita/sentimen: {context.get('note', 'tidak tersedia')}."]

    bias = str(context.get("bias", "NO_CLEAR_BIAS"))
    lines = [
        f"- Sentimen FXStreet via VIFX (heuristik judul/ringkasan): {bias}.",
        f"  Fetch: {context.get('fetched_utc', 'unknown')}; bukan sinyal trading tervalidasi.",
    ]
    tech = str(technical_bias or "").upper()
    if tech in ("BULLISH", "BEARISH") and bias in ("BULLISH", "BEARISH"):
        relation = "searah" if tech == bias else "berlawanan"
        lines.append(f"  Konteks: teknikal {tech.lower()} dan berita {relation} ({bias.lower()}).")
    for item in context.get("articles", [])[:MAX_ARTICLES]:
        title = re.sub(r"\s+", " ", str(item.get("title", ""))).strip()
        if len(title) > 110:
            title = title[:107].rstrip() + "..."
        lines.append(
            f"  {item.get('published', '?')} [{item.get('sentiment', 'NEUTRAL')}] {title}"
        )
        url = str(item.get("url", "") or "")
        if url and urlparse(url).scheme in ("http", "https"):
            lines.append(f"    {url}")
    lines.append("  Catatan: berita hanya memberi konteks; keputusan teknikal tetap terpisah.")
    return lines
