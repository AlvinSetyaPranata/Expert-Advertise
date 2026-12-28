"""Upload / download research reports on the VPS gateway (never sent to WA).

PC -> VPS gateway:
  POST /report   {"text": "...", "account": "...", "node": "..."}  (bearer token)
  GET  /report   -> plain text report log (bearer token)

The research report is saved as a log on the VPS; only bot status and the daily
trading suggestion go to WhatsApp.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain.gateway.channels import SendError, _post_json, _urlopen, env


def report_url(args=None) -> str:
    """Resolve the /report endpoint from --report-url, env, or WA_WEBHOOK_URL."""
    explicit = (getattr(args, "report_url", None) or env("WA_REPORT_URL")).strip()
    if explicit:
        return explicit
    hook = (getattr(args, "webhook_url", None) or env("WA_WEBHOOK_URL")).strip()
    if not hook:
        return ""
    hook = hook.rstrip("/")
    if hook.endswith("/notify"):
        return hook[:-len("/notify")] + "/report"
    return hook + "/report"


def report_token(args=None) -> str:
    return (getattr(args, "report_token", None)
            or getattr(args, "webhook_token", None)
            or env("WA_REPORT_TOKEN", "WA_WEBHOOK_TOKEN")).strip()


def upload_report(text: str, args=None, meta: dict | None = None,
                  timeout: float = 20.0) -> dict:
    """Append a research report to the VPS log. Returns {"bytes":..., "ts":...}."""
    url = report_url(args)
    token = report_token(args)
    if not url:
        raise SendError("set WA_REPORT_URL or WA_WEBHOOK_URL (for /report)")
    payload = {"text": text, "kind": "research_report"}
    if meta:
        payload.update(meta)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    status, body = _post_json(url, payload, headers, timeout)
    if not 200 <= status < 300:
        raise SendError(f"report upload: HTTP {status} {body[:160]}")
    try:
        data = json.loads(body)
    except ValueError as exc:
        raise SendError("report upload: bad JSON response") from exc
    if not data.get("ok"):
        raise SendError(f"report upload failed: {body[:160]}")
    return data


def download_report(url: str, token: str, out: Path | None = None,
                    timeout: float = 20.0) -> str:
    """GET the VPS report log as plain text and optionally write it to ``out``."""
    url = (url or "").strip()
    if not url:
        raise SendError("set --url or WA_REPORT_URL / WA_WEBHOOK_URL")
    req = urllib.request.Request(url, method="GET")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with _urlopen(req, timeout) as resp:
            status = resp.status
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        raise SendError(f"report download: HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise SendError(f"report download unreachable: {exc}") from exc
    if not 200 <= status < 300:
        raise SendError(f"report download: HTTP {status}")
    text = raw.decode("utf-8", errors="replace")
    if out is not None:
        temp_path = None
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="wb", prefix=f".{out.name}.", suffix=".tmp",
                dir=out.parent, delete=False,
            ) as temp_file:
                temp_path = Path(temp_file.name)
                temp_file.write(raw)
                temp_file.flush()
                os.fsync(temp_file.fileno())
            os.replace(temp_path, out)
        except OSError as exc:
            if temp_path is not None:
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise SendError(f"could not save report to {out}: {exc}") from exc
    return text
