r"""
Unified bot notification service (PC -> VPS gateway -> WA/Telegram).

Combines:
- Real-time open/close position notifications (Pattern/Harmonic magics)
- Daily trading suggestion (RSI PRZ + volume)
- Separate RSI threshold alerts on closed M1/M5/M15/M30/H1 candles
- Periodic bot status (WhatsApp) + daily trading suggestion (WhatsApp)
- Periodic research report saved to the VPS log (never sent to WhatsApp)

Run:
  .\venv\Scripts\python.exe -m brain.notify.bot_service --channel webhook --notify-start --daily-suggestion --rsi-alerts --send-status-now --status-interval 3600 --report-interval 3600
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import MetaTrader5 as mt5

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except Exception:
    pass

from brain.notify.open_orders import (
    WATCH_MAGICS, DEFAULT_LOG, TS_FORMAT,
    open_terminal, deliver, SendError,
    format_message, format_startup_message, send_heartbeat, _heartbeat_url,
    bot_open_label, _side, _layer, _utc_naive,
)
from brain.notify.rsi_prz_watch import (
    compute_tf, build_message as build_prz_message, fetch_classic_pivots, TF_MAP, rsi_wilder,
)
from brain.notify.report_log import upload_report, report_url
from brain.notify.news_context import fetch_news_context, format_news_context

SERVICE_STATE = ROOT / "brain" / "notify" / "bot_service_state.json"
RSI_SIGNAL_TFS = {
    "M1": mt5.TIMEFRAME_M1,
    "M5": mt5.TIMEFRAME_M5,
    "M10": mt5.TIMEFRAME_M10,
    "M15": mt5.TIMEFRAME_M15,
    "M30": mt5.TIMEFRAME_M30,
    "H1": mt5.TIMEFRAME_H1,
}
RSI_SIGNAL_TRIGGER_TFS = ("M1", "M5", "M15", "M30", "H1")
RSI_SIGNAL_PERIOD = 14
RSI_SIGNAL_LOW = 30.0
RSI_SIGNAL_HIGH = 70.0
RSI_SIGNAL_NEAR_POINTS = 3.0


def load_service_state(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"sent": {}, "known": {}, "sent_open": {}, "sent_close": {}}


def save_service_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
    tmp.replace(path)


def bars_for_months(tf_name: str, months: int) -> int:
    per_day = {"M15": 96, "M30": 48, "H1": 24, "H4": 6}.get(tf_name, 24)
    return max(200, months * 22 * per_day)


def build_suggestion_message(symbol: str, months: int = 6, lookback: int = 50) -> str:
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        return f"Pattern Bot\n{symbol}\nPRICE BERJALAN: -\n\nData tick tidak tersedia."
    price = float(tick.bid)
    results = []
    for name in ("M15", "M30", "H1", "H4"):
        tf = TF_MAP.get(name)
        if tf is None:
            continue
        lb = lookback if lookback > 0 else bars_for_months(name, months)
        results.append(compute_tf(symbol, name, tf, lb, 14, 30.0, 70.0))
    pivots = fetch_classic_pivots(symbol)
    return build_prz_message(symbol, results, [], price=price, pivots=pivots)


def fetch_rsi_signal_values(symbol: str) -> dict[str, float | None]:
    """Get RSI(14) from the last closed MT5 candle for each signal timeframe."""
    out = {}
    for name, timeframe in RSI_SIGNAL_TFS.items():
        try:
            # start_pos=1 begins at the last closed candle; no forming candle is used.
            rates = mt5.copy_rates_from_pos(symbol, timeframe, 1, 100)
            if rates is None or len(rates) <= RSI_SIGNAL_PERIOD:
                out[name] = None
                continue
            closes = [float(row["close"]) for row in rates]
            values = rsi_wilder(closes, RSI_SIGNAL_PERIOD)
            value = float(values[-1])
            out[name] = value if math.isfinite(value) else None
        except Exception:
            out[name] = None
    return out


def format_rsi_signal_message(symbol: str, values: dict[str, float | None],
                              news_context: dict | None = None) -> str:
    lines = ["NOTIFIKASI SINYAL RSI", "", symbol, ""]
    for name in RSI_SIGNAL_TFS:
        value = values.get(name)
        value_text = "-" if value is None else f"{value:.1f}%"
        lines.append(f"{name} => {value_text}")
    lines += ["", "ANALISIS:"]
    analyses = []
    for name in RSI_SIGNAL_TRIGGER_TFS:
        value = values.get(name)
        if value is None:
            continue
        if value <= RSI_SIGNAL_LOW:
            analyses.append(f"{name}: RSI {value:.1f} - oversold (<=30); berpotensi jenuh jual, tunggu konfirmasi bullish.")
        elif value <= RSI_SIGNAL_LOW + RSI_SIGNAL_NEAR_POINTS:
            analyses.append(f"{name}: RSI {value:.1f} - mendekati oversold (30-33); pantau, belum melewati level 30.")
        elif value >= RSI_SIGNAL_HIGH:
            analyses.append(f"{name}: RSI {value:.1f} - overbought (>=70); berpotensi jenuh beli, tunggu konfirmasi bearish.")
        elif value >= RSI_SIGNAL_HIGH - RSI_SIGNAL_NEAR_POINTS:
            analyses.append(f"{name}: RSI {value:.1f} - mendekati overbought (67-70); pantau, belum melewati level 70.")
    if analyses:
        lines.extend(f"- {analysis}" for analysis in analyses)
    else:
        lines.append("- Tidak ada timeframe yang sedang berada di zona sinyal.")
    if news_context is None:
        news_context = fetch_news_context(symbol)
    lines += ["", "KONTEKS BERITA & SENTIMEN:"]
    lines.extend(format_news_context(news_context))
    return "\n".join(lines)


def send_rsi_signal_if_needed(args, state: dict) -> bool:
    """Send one separate signal when RSI enters an extreme or its 3-point approach band."""
    values = fetch_rsi_signal_values(args.symbol)
    previous = dict(state.get("rsi_active", {}))
    current = dict(previous)

    for name, value in values.items():
        if name not in RSI_SIGNAL_TRIGGER_TFS:
            continue
        if value is None:
            continue  # retain previous state if MT5 has no data for this timeframe
        if value <= RSI_SIGNAL_LOW + RSI_SIGNAL_NEAR_POINTS:
            current[name] = "LOW_ZONE"
        elif value >= RSI_SIGNAL_HIGH - RSI_SIGNAL_NEAR_POINTS:
            current[name] = "HIGH_ZONE"
        else:
            current.pop(name, None)

    entered = any(previous.get(name) != side for name, side in current.items())
    if entered:
        deliver(format_rsi_signal_message(args.symbol, values), args)
        state["rsi_active"] = current
        print("[RSI signal sent]")
        return True

    if current != previous:
        state["rsi_active"] = current
        return True
    return False


CLOSE_LOG = ROOT / "brain" / "notify" / "closed_positions.csv"

def _deal_reason_text(reason: int) -> str:
    mapping = {
        getattr(mt5, "DEAL_REASON_SL", 4): "SL",
        getattr(mt5, "DEAL_REASON_TP", 5): "TP",
        getattr(mt5, "DEAL_REASON_SO", 2): "SO",
        getattr(mt5, "DEAL_REASON_CLIENT", 0): "MANUAL",
        getattr(mt5, "DEAL_REASON_EXPERT", 1): "EA",
        getattr(mt5, "DEAL_REASON_MOBILE", 3): "MOBILE",
        getattr(mt5, "DEAL_REASON_WEB", 6): "WEB",
    }
    return mapping.get(int(reason), f"REASON_{int(reason)}")


def evaluate_close(pos_snapshot: dict, close_price: float | None, profit: float | None, deal_reason: int | None) -> dict:
    open_price = float(pos_snapshot.get("price_open", 0) or 0)
    sl = float(pos_snapshot.get("sl", 0) or 0)
    tp = float(pos_snapshot.get("tp", 0) or 0)
    side = str(pos_snapshot.get("side", ""))
    risk = abs(open_price - sl) if sl > 0 else 0.0
    reward = abs(tp - open_price) if tp > 0 else 0.0
    rr_plan = (reward / risk) if risk > 0 else None
    rr_actual = None
    if close_price is not None and risk > 0:
        if side == "BUY":
            rr_actual = (close_price - open_price) / risk
        elif side == "SELL":
            rr_actual = (open_price - close_price) / risk

    reason_text = _deal_reason_text(deal_reason) if deal_reason is not None else "UNKNOWN"
    # infer SL/TP by proximity if reason unknown
    if reason_text.startswith("REASON_") and close_price is not None:
        if sl > 0 and abs(close_price - sl) <= max(0.05, abs(open_price - sl) * 0.05):
            reason_text = "SL"
        elif tp > 0 and abs(close_price - tp) <= max(0.05, abs(tp - open_price) * 0.05):
            reason_text = "TP"

    result = "UNKNOWN"
    if profit is not None:
        result = "WIN" if profit > 0 else "LOSS" if profit < 0 else "BE"
    elif reason_text == "TP":
        result = "WIN"
    elif reason_text == "SL":
        result = "LOSS"

    eval_text = "BAGUS" if result == "WIN" else "PERLU EVALUASI" if result == "LOSS" else "NETRAL"
    return {
        "reason": reason_text,
        "result": result,
        "eval": eval_text,
        "risk": risk,
        "reward_plan": reward,
        "rr_plan": rr_plan,
        "rr_actual": rr_actual,
    }


def append_close_log(row: dict) -> None:
    CLOSE_LOG.parent.mkdir(parents=True, exist_ok=True)
    exists = CLOSE_LOG.exists()
    header = ["time_close","ticket","bot","symbol","side","lot","open","close","sl","tp","profit","close_reason","result","eval","rr_plan","rr_actual","open_time","account"]
    with CLOSE_LOG.open("a", encoding="utf-8", newline="") as f:
        import csv
        w = csv.DictWriter(f, fieldnames=header)
        if not exists:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in header})


def format_close_message(ticket: int, pos_snapshot: dict, account: int | None = None) -> str:
    sym = pos_snapshot.get("symbol", "?")
    side = pos_snapshot.get("side", "?")
    lot = float(pos_snapshot.get("volume", 0) or 0)
    open_price = float(pos_snapshot.get("price_open", 0) or 0)
    sl = float(pos_snapshot.get("sl", 0) or 0)
    tp = float(pos_snapshot.get("tp", 0) or 0)
    magic = int(pos_snapshot.get("magic", 0) or 0)
    bot = bot_open_label(magic)

    close_price = None
    profit = None
    close_time = None
    deal_reason = None
    try:
        deals = mt5.history_deals_get(position=ticket)
        if deals:
            d = deals[-1]
            close_price = float(getattr(d, "price", 0) or 0)
            profit = float(getattr(d, "profit", 0) or 0)
            profit += float(getattr(d, "swap", 0) or 0)
            profit += float(getattr(d, "commission", 0) or 0)
            close_time = _utc_naive(getattr(d, "time", 0)).strftime(TS_FORMAT)
            deal_reason = int(getattr(d, "reason", -1))
    except Exception:
        pass

    ev = evaluate_close(pos_snapshot, close_price, profit, deal_reason)

    # log to file
    try:
        append_close_log({
            "time_close": close_time or datetime.now(timezone.utc).strftime(TS_FORMAT),
            "ticket": ticket,
            "bot": bot,
            "symbol": sym,
            "side": side,
            "lot": f"{lot:.2f}",
            "open": f"{open_price:.2f}",
            "close": "" if close_price is None else f"{close_price:.2f}",
            "sl": f"{sl:.2f}",
            "tp": f"{tp:.2f}",
            "profit": "" if profit is None else f"{profit:.2f}",
            "close_reason": ev["reason"],
            "result": ev["result"],
            "eval": ev["eval"],
            "rr_plan": "" if ev["rr_plan"] is None else f"{ev['rr_plan']:.2f}",
            "rr_actual": "" if ev["rr_actual"] is None else f"{ev['rr_actual']:.2f}",
            "open_time": pos_snapshot.get("time_open", ""),
            "account": account or "",
        })
    except Exception:
        pass

    lines = [f"{bot} | POSISI DITUTUP"]
    if account:
        lines[0] += f" | {account}"
    lines.append(f"{sym}  {side}  {lot:.2f}")
    lines.append(f"harga buka   {open_price:.2f}")
    if close_price is not None:
        lines.append(f"harga tutup  {close_price:.2f}")
    if profit is not None:
        sign = "+" if profit >= 0 else ""
        lines.append(f"profit       {sign}{profit:.2f}")
    lines.append(f"alasan tutup {ev['reason']}")
    lines.append(f"hasil        {ev['result']} ({ev['eval']})")
    if ev["rr_actual"] is not None:
        lines.append(f"RR aktual    {ev['rr_actual']:.2f}")
    elif ev["rr_plan"] is not None:
        lines.append(f"RR rencana   {ev['rr_plan']:.2f}")
    lines.append(f"tiket {ticket} | {_layer(magic)}")
    lines.append(f"waktu {close_time or datetime.now(timezone.utc).strftime(TS_FORMAT)}")
    lines.append("Laporan: brain/notify/closed_positions.csv")
    return "\n".join(lines)


def snapshot_position(pos) -> dict:
    return {
        "ticket": int(pos.ticket),
        "symbol": str(pos.symbol),
        "side": _side(pos.type),
        "volume": float(pos.volume),
        "price_open": float(pos.price_open),
        "sl": float(pos.sl),
        "tp": float(pos.tp),
        "magic": int(pos.magic),
        "time_open": _utc_naive(pos.time).strftime(TS_FORMAT),
    }


def _digits(symbol: str) -> int:
    info = mt5.symbol_info(symbol)
    return int(getattr(info, "digits", 2) or 2)


def poll_positions(mt5_mod, args, state: dict, rows: list) -> tuple[int, int]:
    """Return (opens_sent, closes_sent)."""
    known = state.setdefault("known", {})
    sent_open = state.setdefault("sent_open", {})
    sent_close = state.setdefault("sent_close", {})
    magics = set(args.magics)
    positions = mt5_mod.positions_get() or []
    current = {}
    opens = closes = 0

    for pos in positions:
        if int(pos.magic) not in magics:
            continue
        ticket = str(int(pos.ticket))
        current[ticket] = snapshot_position(pos)
        if ticket not in known:
            known[ticket] = current[ticket]
            if ticket in sent_open:
                continue
            reason = ""
            msg = format_message(pos, reason=reason, account=args._login, digits=_digits(pos.symbol), bot=None)
            try:
                deliver(msg, args)
                sent_open[ticket] = int(time.time())
                opens += 1
                print(f"[open] ticket={ticket}")
            except SendError as exc:
                print(f"[send failed open] {exc}")

    for ticket, snap in list(known.items()):
        if ticket in current:
            continue
        if ticket in sent_close:
            known.pop(ticket, None)
            continue
        msg = format_close_message(int(ticket), snap, account=args._login)
        try:
            deliver(msg, args)
            sent_close[ticket] = int(time.time())
            closes += 1
            known.pop(ticket, None)
            print(f"[close] ticket={ticket}")
        except SendError as exc:
            print(f"[send failed close] {exc}")

    for store in (sent_open, sent_close):
        if len(store) > 5000:
            for k in sorted(store)[:2500]:
                store.pop(k, None)
    return opens, closes


def send_daily_suggestion(args, state: dict) -> bool:
    day = datetime.now(timezone.utc).strftime("%Y%m%d")
    key = f"daily_suggestion|{day}|{args.symbol}"
    sent = state.setdefault("sent", {})
    if key in sent:
        return False
    msg = build_suggestion_message(args.symbol, months=args.months, lookback=args.lookback)
    deliver(msg, args)
    sent[key] = int(time.time())
    print(f"[daily suggestion sent] {args.symbol}")
    return True


def format_status_message(info, args, state: dict) -> str:
    """Periodic bot status for WA (Indonesian); no research report content."""
    when = datetime.now(timezone.utc).strftime(TS_FORMAT)
    login = getattr(info, "login", args._login)
    server = getattr(info, "server", "") or ""
    currency = getattr(info, "currency", "") or ""
    balance = getattr(info, "balance", None)
    equity = getattr(info, "equity", None)
    positions = []
    for pos in (mt5.positions_get() or []):
        if int(pos.magic) not in set(args.magics):
            continue
        positions.append(pos)
    lines = [
        "Pattern / Harmonic / Volume bot open | STATUS BOT",
        f"akun     {login}" + (f" ({server})" if server else ""),
    ]
    if balance is not None and equity is not None:
        lines.append(f"saldo    {float(balance):.2f} {currency} | ekuitas {float(equity):.2f}")
    lines.append(f"posisi terbuka  {len(positions)}")
    for pos in positions[:8]:
        magic = int(pos.magic)
        lines.append(f"- {bot_open_label(magic)} {pos.symbol} {_side(pos.type)} {float(pos.volume):.2f} | tiket {pos.ticket}")
    if len(positions) > 8:
        lines.append(f"  ... +{len(positions) - 8} posisi lain")
    lines.append(f"magic    {','.join(str(m) for m in args.magics)}")
    lines.append("saran harian  aktif" if args.daily_suggestion else "saran harian  nonaktif")
    lines.append("sinyal RSI    aktif" if args.rsi_alerts else "sinyal RSI    nonaktif")
    lines.append(f"laporan riset  log VPS ({report_url(args) or 'belum dikonfigurasi'})")
    lines.append(when)
    return "\n".join(lines)


def send_status_message(info, args, state: dict, force: bool = False) -> bool:
    now = datetime.now(timezone.utc)
    key = f"status|{now.strftime('%Y%m%d%H')}"
    sent = state.setdefault("sent", {})
    if not force and key in sent:
        return False
    deliver(format_status_message(info, args, state), args)
    sent[key] = int(time.time())
    print("[bot status sent]")
    return True


def send_research_report(args, state: dict, force: bool = False) -> bool:
    """Save the research report to the VPS log; NEVER send it to WhatsApp."""
    now = datetime.now(timezone.utc)
    key = f"report_upload|{now.strftime('%Y%m%d%H')}"
    sent = state.setdefault("sent", {})
    if not force and key in sent:
        return False
    from brain.notify.pattern_report import (
        build_open_order_report, load_patternbot, load_harmonic_ea_log, load_volume_ea_log,
        FILES, HARMONIC_EA_CSV, HARMONIC_EA_CSV_FALLBACK, VOLUME_EA_CSV
    )
    p = load_patternbot(FILES)
    ea = load_harmonic_ea_log(HARMONIC_EA_CSV, HARMONIC_EA_CSV_FALLBACK)
    vol = load_volume_ea_log(VOLUME_EA_CSV)
    msg = build_open_order_report(ea, p, vol)
    info = upload_report(msg, args, meta={"account": getattr(args, "_login", None),
                                          "node": getattr(args, "account_label", None)})
    sent[key] = int(time.time())
    print(f"[research report saved to VPS] bytes={info.get('bytes', '?')} path={info.get('path', '?')}")
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Unified bot notifications: open/close + daily suggestion + RSI signals + research report")
    ap.add_argument("--channel", default=os.environ.get("REPORT_CHANNEL", os.environ.get("WA_CHANNEL", "stdout")))
    ap.add_argument("--webhook-url", default=os.environ.get("WA_WEBHOOK_URL"))
    ap.add_argument("--webhook-token", default=os.environ.get("WA_WEBHOOK_TOKEN"))
    ap.add_argument("--symbol", default=os.environ.get("MT5_SYMBOL", "XAUUSD"))
    ap.add_argument("--lookback", type=int, default=50, help="closed bars to scan per TF (default 50)")
    ap.add_argument("--months", type=int, default=6, help="used only when --lookback 0")
    ap.add_argument("--magics", default=",".join(str(m) for m in WATCH_MAGICS))
    ap.add_argument("--interval", type=float, default=5.0, help="position poll seconds")
    ap.add_argument("--report-interval", type=int, default=3600, help="seconds between research report uploads to VPS log (0=off; never WA)")
    ap.add_argument("--report-url", default=os.environ.get("WA_REPORT_URL"), help="VPS GET/POST /report URL (derived from WA_WEBHOOK_URL by default)")
    ap.add_argument("--report-token", default=os.environ.get("WA_REPORT_TOKEN"), help="bearer token for /report (default WA_WEBHOOK_TOKEN)")
    ap.add_argument("--status-interval", type=int, default=3600, help="seconds between bot status WA messages (0=off)")
    ap.add_argument("--send-status-now", action="store_true", help="send one bot status message on startup")
    ap.add_argument("--daily-suggestion", action="store_true", help="send trading suggestion once per day")
    ap.add_argument("--rsi-alerts", action="store_true",
                    help="send a separate message when closed-candle RSI is <=33 or >=67 on M1/M5/M15/M30/H1 (hard levels 30/70)")
    ap.add_argument("--send-report-now", action="store_true", help="upload one research report on startup")
    ap.add_argument("--notify-start", action="store_true")
    ap.add_argument("--mode", default=None)
    ap.add_argument("--account-label", default=None)
    ap.add_argument("--log", default=str(DEFAULT_LOG))
    ap.add_argument("--pattern-log", default="")
    ap.add_argument("--ea-log", default="")
    ap.add_argument("--heartbeat", action="store_true")
    ap.add_argument("--heartbeat-url", default=os.environ.get("WA_HEARTBEAT_URL"))
    ap.add_argument("--heartbeat-interval", type=float, default=60.0)
    ap.add_argument("--heartbeat-token", default=os.environ.get("WA_WEBHOOK_TOKEN"))
    ap.add_argument("--state", default=str(SERVICE_STATE))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args(argv)

    args.magics = [int(x.strip()) for x in str(args.magics).split(",") if x.strip()]

    if args.dry_run:
        print("bot_service dry-run")
        print(f"symbol={args.symbol} months={args.months} magics={args.magics} report_interval={args.report_interval}s daily={args.daily_suggestion} rsi_alerts={args.rsi_alerts}")
        return 0

    mt5_mod, info = open_terminal(None)
    args._login = int(info.login)
    if args.account_label is None:
        args.account_label = str(info.login)

    state_path = Path(args.state)
    state = load_service_state(state_path)
    rows = []

    if args.notify_start:
        try:
            deliver(format_startup_message(info, args), args)
            print("[startup sent]")
        except SendError as exc:
            print(f"[startup failed] {exc}")

    hb_url = _heartbeat_url(args)
    if args.heartbeat and hb_url:
        ok = send_heartbeat(args, info, status="init")
        print(f"heartbeat init {'sent' if ok else 'FAILED'} -> {hb_url}")

    last_hb = time.monotonic()
    last_report = 0.0
    last_status = 0.0

    # prime known positions so we don't spam old opens
    for pos in (mt5_mod.positions_get() or []):
        if int(pos.magic) not in set(args.magics):
            continue
        t = str(int(pos.ticket))
        state.setdefault("known", {})[t] = snapshot_position(pos)
    save_service_state(state_path, state)

    def one_cycle():
        nonlocal last_report, last_hb, last_status, rows
        rows = []
        opens, closes = poll_positions(mt5_mod, args, state, rows)
        if opens or closes:
            save_service_state(state_path, state)

        now = time.monotonic()
        if args.daily_suggestion:
            try:
                if send_daily_suggestion(args, state):
                    save_service_state(state_path, state)
            except Exception as exc:
                print(f"[daily suggestion failed] {exc}")

        if args.rsi_alerts:
            try:
                if send_rsi_signal_if_needed(args, state):
                    save_service_state(state_path, state)
            except Exception as exc:
                print(f"[RSI signal failed] {exc}")

        if args.send_report_now and last_report == 0.0:
            try:
                send_research_report(args, state, force=True)
                save_service_state(state_path, state)
                last_report = now
            except Exception as exc:
                print(f"[report upload failed] {exc}")

        if args.report_interval > 0 and (now - last_report) >= args.report_interval:
            try:
                send_research_report(args, state)
                save_service_state(state_path, state)
                last_report = now
            except Exception as exc:
                print(f"[report upload failed] {exc}")

        if args.send_status_now and last_status == 0.0:
            try:
                send_status_message(info, args, state, force=True)
                save_service_state(state_path, state)
                last_status = now
            except Exception as exc:
                print(f"[status failed] {exc}")

        if args.status_interval > 0 and (now - last_status) >= args.status_interval:
            try:
                send_status_message(info, args, state)
                save_service_state(state_path, state)
                last_status = now
            except Exception as exc:
                print(f"[status failed] {exc}")

        if args.heartbeat and hb_url and (now - last_hb) >= max(10.0, args.heartbeat_interval):
            send_heartbeat(args, info, status="ok")
            last_hb = now

    try:
        if args.once:
            one_cycle()
            print("once done")
            return 0
        print(f"bot_service running: symbol={args.symbol} magics={args.magics} interval={args.interval}s daily={args.daily_suggestion} rsi_alerts={args.rsi_alerts} report_interval={args.report_interval}s")
        while True:
            try:
                one_cycle()
            except SendError as exc:
                print(f"[send error] {exc}")
            except Exception as exc:
                print(f"[cycle error] {exc}")
            time.sleep(max(1.0, args.interval))
    except KeyboardInterrupt:
        print("stopped")
        return 0
    finally:
        try:
            mt5.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
