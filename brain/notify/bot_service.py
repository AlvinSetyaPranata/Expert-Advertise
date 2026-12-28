"""
Unified bot notification service (PC -> VPS gateway -> WA/Telegram).

Combines:
- Real-time open/close position notifications (Pattern/Harmonic magics)
- Daily trading suggestion (RSI PRZ + volume)
- Periodic research report summary (Pattern/Harmonic/Volume)

Run:
  .\venv\Scripts\python.exe -m brain.notify.bot_service --channel webhook --notify-start --daily-suggestion --report-interval 3600
"""
from __future__ import annotations

import argparse
import json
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
from brain.notify.rsi_prz_watch import compute_tf, market_suggestion, TF_MAP

SERVICE_STATE = ROOT / "brain" / "notify" / "bot_service_state.json"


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


def build_suggestion_message(symbol: str, months: int = 6) -> str:
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        return f"ANALISIS RSI PRZ\nSimbol: {symbol}\nTidak ada tick/data."
    price = float(tick.bid)
    results = []
    for name in ("M15", "M30", "H1", "H4"):
        tf = TF_MAP.get(name)
        if tf is None:
            continue
        results.append(compute_tf(symbol, name, tf, bars_for_months(name, months), 14, 30.0, 70.0))
    lines = ["ANALISIS RSI PRZ HARIAN", f"Simbol: {symbol}", f"Jendela belajar: {months} bulan terakhir", "Hanya analisis (bukan order)", ""]
    lines.extend(market_suggestion(results, price))
    lines.append("")
    for r in results:
        rvol = r.get("rvol")
        vol_s = f" RVOL={rvol:.2f}x" if isinstance(rvol, (int, float)) else ""
        lines.append(f"[{r['tf']}] close={r.get('last_close',0):.2f} RSI={('n/a' if r.get('last_rsi') is None else f"{float(r.get('last_rsi')):.1f}")}{vol_s}")
        if r.get("error"):
            lines.append(f"  err: {r['error']}")
            continue
        os_s = r.get("oversold"); ob_s = r.get("overbought")
        if os_s:
            lines.append(f"  OS<=30: n={os_s.count} PRZ {os_s.avg_low:.2f}-{os_s.avg_high:.2f}")
        else:
            lines.append("  OS<=30: -")
        if ob_s:
            lines.append(f"  OB>=70: n={ob_s.count} PRZ {ob_s.avg_low:.2f}-{ob_s.avg_high:.2f}")
        else:
            lines.append("  OB>=70: -")
    lines.append("")
    lines.append("Rute: PC->VPS->WA")
    return "\n".join(lines).strip()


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
    msg = build_suggestion_message(args.symbol, months=args.months)
    deliver(msg, args)
    sent[key] = int(time.time())
    print(f"[daily suggestion sent] {args.symbol}")
    return True


def send_research_report(args, state: dict, force: bool = False) -> bool:
    now = datetime.now(timezone.utc)
    key = f"report|{now.strftime('%Y%m%d%H')}"
    sent = state.setdefault("sent", {})
    if not force and key in sent:
        return False
    from brain.notify.pattern_report import (
        build_open_order_report, load_patternbot, load_harmonic_ea_log, load_volume_ea_log,
        DEFAULT_PATTERN_LOG, DEFAULT_EA_LOG, DEFAULT_EA_LOG_FALLBACK, DEFAULT_VOLUME_LOG
    )
    files_dir = DEFAULT_PATTERN_LOG.parent
    p = load_patternbot(files_dir)
    ea = load_harmonic_ea_log(DEFAULT_EA_LOG, DEFAULT_EA_LOG_FALLBACK)
    vol = load_volume_ea_log(DEFAULT_VOLUME_LOG)
    msg = build_open_order_report(ea, p, vol)
    deliver(msg, args)
    sent[key] = int(time.time())
    print("[research report sent]")
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Unified bot notifications: open/close + daily suggestion + research report")
    ap.add_argument("--channel", default=os.environ.get("REPORT_CHANNEL", os.environ.get("WA_CHANNEL", "stdout")))
    ap.add_argument("--webhook-url", default=os.environ.get("WA_WEBHOOK_URL"))
    ap.add_argument("--webhook-token", default=os.environ.get("WA_WEBHOOK_TOKEN"))
    ap.add_argument("--symbol", default=os.environ.get("MT5_SYMBOL", "XAUUSD"))
    ap.add_argument("--months", type=int, default=6)
    ap.add_argument("--magics", default=",".join(str(m) for m in WATCH_MAGICS))
    ap.add_argument("--interval", type=float, default=5.0, help="position poll seconds")
    ap.add_argument("--report-interval", type=int, default=3600, help="seconds between research report sends (0=off)")
    ap.add_argument("--daily-suggestion", action="store_true", help="send trading suggestion once per day")
    ap.add_argument("--send-report-now", action="store_true", help="send one research report on startup")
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
        print(f"symbol={args.symbol} months={args.months} magics={args.magics} report_interval={args.report_interval}s daily={args.daily_suggestion}")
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

    # prime known positions so we don't spam old opens
    for pos in (mt5_mod.positions_get() or []):
        if int(pos.magic) not in set(args.magics):
            continue
        t = str(int(pos.ticket))
        state.setdefault("known", {})[t] = snapshot_position(pos)
    save_service_state(state_path, state)

    def one_cycle():
        nonlocal last_report, last_hb, rows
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

        if args.send_report_now and last_report == 0.0:
            try:
                send_research_report(args, state, force=True)
                save_service_state(state_path, state)
                last_report = now
            except Exception as exc:
                print(f"[report failed] {exc}")

        if args.report_interval > 0 and (now - last_report) >= args.report_interval:
            try:
                send_research_report(args, state)
                save_service_state(state_path, state)
                last_report = now
            except Exception as exc:
                print(f"[report failed] {exc}")

        if args.heartbeat and hb_url and (now - last_hb) >= max(10.0, args.heartbeat_interval):
            send_heartbeat(args, info, status="ok")
            last_hb = now

    try:
        if args.once:
            one_cycle()
            print("once done")
            return 0
        print(f"bot_service running: symbol={args.symbol} magics={args.magics} interval={args.interval}s daily={args.daily_suggestion} report_interval={args.report_interval}s")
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
