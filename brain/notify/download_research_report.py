"""Download the VPS research report log for local analysis.

Usage:
  .\\venv\\Scripts\\python.exe -m brain.notify.download_research_report --out research_report.log
  .\\venv\\Scripts\\python.exe -m brain.notify.download_research_report --stdout --tail 80

The endpoint is resolved from --url / WA_REPORT_URL, or by replacing /notify
with /report in WA_WEBHOOK_URL. The token comes from --token / WA_WEBHOOK_TOKEN.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except Exception:
    pass

from brain.notify.report_log import download_report, report_url, report_token, SendError


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Download research report log from VPS gateway")
    ap.add_argument("--url", "--report-url", dest="url", default=None,
                    help="GET /report URL (default from WA_REPORT_URL / WA_WEBHOOK_URL)")
    ap.add_argument("--token", "--report-token", dest="token", default=None,
                    help="bearer token (default from WA_REPORT_TOKEN / WA_WEBHOOK_TOKEN)")
    ap.add_argument("--out", default=str(ROOT / "research_report.log"),
                    help="output file (use --stdout to skip writing)")
    ap.add_argument("--stdout", action="store_true", help="print report to stdout")
    ap.add_argument("--tail", type=int, default=0, help="print last N lines (0=all with --stdout)")
    ap.add_argument("--timeout", type=float, default=30.0, help="request timeout in seconds")
    args = ap.parse_args(argv)

    if args.tail < 0:
        ap.error("--tail must be zero or greater")
    if args.timeout <= 0:
        ap.error("--timeout must be greater than zero")

    url = args.url or report_url()
    token = args.token or report_token()
    if not token:
        print("[download failed] set WA_REPORT_TOKEN / WA_WEBHOOK_TOKEN or pass --token", file=sys.stderr)
        return 2
    try:
        text = download_report(url, token, None if args.stdout else Path(args.out), timeout=args.timeout)
    except SendError as exc:
        print(f"[download failed] {exc}", file=sys.stderr)
        return 2

    if not args.stdout:
        print(f"research report saved: {args.out} ({len(text)} chars)")
    if args.stdout or args.tail > 0:
        lines = text.splitlines()
        if args.tail > 0:
            lines = lines[-args.tail:]
        print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
