"""FastAPI Web GUI for NSE F&O Base Breakout Strategy (base_breakout_live.py)

Matches EXACTLY the logic in base_breakout_live.py:
- Universe: NSE F&O stocks (FUTSTK in NFO → NSE-EQ cash tokens)
- Timeframe: 5-minute bars
- Signal: Base Breakout (20-bar tight base + volume + VWAP + EMA9 confirmation)
- Backtest: Intrabar SL/Target, next-candle-open fill, EOD square-off 15:15 IST
- ML: Random Forest + Gradient Boosting classification of winning setups
"""

import io
import os
import sys
import time
import json
from datetime import datetime, timedelta, time as dtime
from pathlib import Path
from typing import Optional, List, Dict, Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.research.smartapi_client import SmartConnectClient, generate_totp
from trading.research.validate import validate_candles, validate_multi_symbols, clean_candle_data
from trading.research.base_breakout_backtest import (
    backtest_single_symbol,
    StrategyConfig,
    generate_summary,
    run_walk_forward_backtest,
)
from trading.research.ml_evaluator import evaluate_ml_models

app = FastAPI(title="NSE F&O Base Breakout Backtest Studio")
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

SCRIP_CACHE = PROJECT_ROOT / "scrip_master.json"
SCRIP_URL = "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"


# Load credentials from .env for GUI pre-fill (never logged)
def _load_env_creds() -> Dict[str, str]:
    env_path = PROJECT_ROOT / ".env"
    creds: Dict[str, str] = {}
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, _, v = line.partition("=")
                creds[k.strip()] = v.strip()
    return creds

_ENV_CREDS = _load_env_creds()
_API_KEY       = _ENV_CREDS.get("ANGEL_API_KEY", "")
_CLIENT_CODE   = _ENV_CREDS.get("ANGEL_CLIENT", "")
_PIN           = _ENV_CREDS.get("ANGEL_PIN", "")
_TOTP_SECRET   = _ENV_CREDS.get("ANGEL_TOTP_SECRET", "")

session_state: Dict[str, Any] = {
    "smart_client": None,
    "universe": [],   # list of {name, symbol, token, exchange, category}
    "symbol_dfs": {}, # name -> DataFrame of 5m candles
    "symbol_exchanges": {}, # name -> exchange string
    "all_trades": [],
    "summary": {},
    "ml_results": {},
    "walk_forward": {},
}


# ─────────────────────────── helpers ────────────────────────────

def load_scrip_master(smart_client: SmartConnectClient) -> List[Dict]:
    """Download or load cached scrip master. Returns NSE-EQ F&O + MCX commodity futures."""
    import requests as req
    if SCRIP_CACHE.exists() and (time.time() - SCRIP_CACHE.stat().st_mtime) < 86400:
        raw = json.loads(SCRIP_CACHE.read_text())
    else:
        r = req.get(SCRIP_URL, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        raw = r.json()
        SCRIP_CACHE.write_text(json.dumps(raw))

    df = pd.DataFrame(raw)

    # ── 1. NSE F&O equity stocks ──
    nfo_names = set(df[(df.exch_seg == "NFO") & (df.instrumenttype == "FUTSTK")]["name"].unique())
    eq = df[
        (df.exch_seg == "NSE") &
        (df.symbol.str.endswith("-EQ")) &
        (df.name.isin(nfo_names))
    ].drop_duplicates("name")[["name", "symbol", "token"]].copy()
    eq["exchange"] = "NSE"
    eq["category"] = "NSE F&O"

    # ── 2. MCX commodity futures (nearest expiry per name) ──
    MCX_NAMES = {
        "CRUDEOIL", "CRUDEOILM", "GOLD", "GOLDM", "GOLDGUINEA", "GOLDPETAL",
        "SILVER", "SILVERM", "SILVERMIC", "NATURALGAS", "NICKEL", "ALUMINIUM",
        "COPPER", "ZINC", "LEAD", "MENTHAOIL", "COTTON",
    }
    mcx = df[
        (df.exch_seg == "MCX") &
        (df.instrumenttype == "FUTCOM") &
        (df.name.isin(MCX_NAMES))
    ].copy()
    if not mcx.empty and "expiry" in mcx.columns:
        mcx["expiry_dt"] = pd.to_datetime(mcx["expiry"], format="%d%b%Y", errors="coerce")
        mcx = mcx[mcx["expiry_dt"] >= pd.Timestamp.now()]
        mcx = mcx.sort_values("expiry_dt").drop_duplicates("name", keep="first")
    else:
        mcx = mcx.drop_duplicates("name", keep="first")
    mcx = mcx[["name", "symbol", "token"]].copy()
    mcx["exchange"] = "MCX"
    mcx["category"] = "MCX Commodity"

    # ── 3. Major Index Futures (Nifty, Bank Nifty, Sensex, Finnifty, Midcpnifty) ──
    IDX_NAMES = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "SENSEX", "BANKEX"}
    idx = df[
        (df.exch_seg.isin(["NFO", "BFO"])) &
        (df.instrumenttype == "FUTIDX") &
        (df.name.isin(IDX_NAMES))
    ].copy()
    if not idx.empty and "expiry" in idx.columns:
        idx["expiry_dt"] = pd.to_datetime(idx["expiry"], format="%d%b%Y", errors="coerce")
        idx = idx[idx["expiry_dt"] >= pd.Timestamp.now()]
        idx = idx.sort_values("expiry_dt").drop_duplicates("name", keep="first")
    else:
        idx = idx.drop_duplicates("name", keep="first")
    idx_res = idx[["name", "symbol", "token", "exch_seg"]].copy()
    idx_res.rename(columns={"exch_seg": "exchange"}, inplace=True)
    idx_res["category"] = "Index Futures"

    # Also add Spot Index benchmarks (NSE Nifty 50, Bank Nifty, BSE Sensex)
    spot_indices = pd.DataFrame([
        {"name": "NIFTY-SPOT", "symbol": "Nifty 50", "token": "99926000", "exchange": "NSE", "category": "Index Futures"},
        {"name": "BANKNIFTY-SPOT", "symbol": "Nifty Bank", "token": "99926009", "exchange": "NSE", "category": "Index Futures"},
        {"name": "SENSEX-SPOT", "symbol": "SENSEX", "token": "99919000", "exchange": "BSE", "category": "Index Futures"},
    ])

    result = pd.concat([idx_res, spot_indices, mcx, eq], ignore_index=True).reset_index(drop=True)
    return result.to_dict("records")


def fetch_5m_candles(smart_client: SmartConnectClient, token: str, exchange: str = "NSE", days: int = 30) -> Optional[pd.DataFrame]:
    """Fetch 5-minute candles in 25-day chunks and sanitize data (dedupe, sort, session filter)."""
    now = datetime.now()
    start_time = "09:00" if exchange == "MCX" else "09:15"
    end_time = "23:30" if exchange == "MCX" else "15:30"

    all_dfs = []
    chunk_days = 25
    curr_end = now
    earliest_allowed = now - timedelta(days=days)

    while curr_end > earliest_allowed:
        curr_start = max(curr_end - timedelta(days=chunk_days), earliest_allowed)
        resp = smart_client.get_candle_data(
            exchange=exchange,
            symbol_token=str(token),
            interval="FIVE_MINUTE",
            from_date=curr_start.strftime(f"%Y-%m-%d {start_time}"),
            to_date=curr_end.strftime(f"%Y-%m-%d {end_time}"),
        )
        if resp and resp.get("status") and resp.get("data"):
            cdf = pd.DataFrame(resp["data"], columns=["datetime", "open", "high", "low", "close", "volume"])
            all_dfs.append(cdf)
        curr_end = curr_start - timedelta(minutes=5)
        time.sleep(0.35)

    if not all_dfs:
        return None

    combined = pd.concat(all_dfs, ignore_index=True)
    cleaned = clean_candle_data(combined, exchange=exchange)
    return cleaned if len(cleaned) > 20 else None


# ─────────────────────────── pages ────────────────────────────

def _build_html() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Angel One Strategy & ML Studio</title>
<link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.0/font/bootstrap-icons.css">
<style>
  body { background:#0f172a; color:#e2e8f0; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; }
  .card { background:#1e293b; border:1px solid #334155; border-radius:10px; margin-bottom:16px; }
  .card-header { background:#334155; border-bottom:1px solid #475569; font-weight:600; color:#38bdf8; padding:10px 16px; }
  .btn-primary { background:#0284c7; border:none; }
  .btn-primary:hover { background:#0369a1; }
  .btn-success { background:#059669; border:none; }
  .btn-success:hover { background:#047857; }
  .btn-warning { background:#d97706; border:none; color:#fff; }
  .stat-box { background:#0f172a; border-radius:8px; padding:12px; border:1px solid #334155; text-align:center; }
  .stat-val { font-size:1.4rem; font-weight:700; color:#38bdf8; }
  .stat-val.pos { color:#10b981; }
  .stat-val.neg { color:#ef4444; }
  .form-control, .form-select { background:#1a2332 !important; color:#f8fafc !important; border:1px solid #475569 !important; }
  .form-control::placeholder { color:#94a3b8 !important; opacity:1; }
  .form-control:focus { box-shadow:0 0 0 2px #0284c7 !important; border-color:#0284c7 !important; }
  .form-label { font-size:0.82rem; color:#cbd5e1; margin-bottom:3px; font-weight:500; }
  .form-check-label { color:#e2e8f0 !important; }
  .form-check-input { border-color:#64748b; }
  .table-dark { --bs-table-bg:#1e293b; color:#e2e8f0; }
  .table-striped>tbody>tr:nth-of-type(odd)>* { background:#162032; }
  .progress-line { height:3px; background:#0284c7; animation:prog 1.5s infinite; }
  @keyframes prog { 0%{width:0%} 100%{width:100%} }
  .badge-pass { background:#059669; color:#fff; }
  .badge-fail { background:#dc2626; color:#fff; }
  .badge-mcx { background:#7c3aed; color:#fff; }
  .badge-idx { background:#ea580c; color:#fff; }
  .badge-nse { background:#0284c7; color:#fff; }
  pre { background:#090d16; padding:10px; border-radius:6px; color:#a5f3fc; max-height:200px; overflow-y:auto; font-size:0.78rem; }
  #log { font-size:0.73rem; color:#94a3b8; height:120px; overflow-y:auto; background:#090d16; padding:8px; border-radius:6px; }
  h4, h5, h6, strong { color:#f1f5f9; }
  small.text-secondary { color:#94a3b8 !important; }
  .text-muted { color:#94a3b8 !important; }
</style>
</head>
<body class="p-3">
<div class="container-fluid">

  <!-- Header -->
  <div class="d-flex align-items-center gap-3 mb-3 pb-2 border-bottom border-secondary">
    <div>
      <h4 class="mb-0 text-info"><i class="bi bi-graph-up-arrow me-2"></i>Angel One Strategy & ML Studio + Live Paper Trading</h4>
      <small class="text-secondary">MCX (Crude/Gold) · NIFTY / BANKNIFTY / SENSEX · Cash Swings · Auto-Refreshes every 5s</small>
    </div>
    <div class="ms-auto d-flex gap-2 align-items-center">
      <span id="paperLiveBadge" class="badge bg-success px-3 py-2">PAPER MODE LIVE</span>
      <span id="loginBadge" class="badge bg-secondary px-3 py-2">Not Logged In</span>
      <span id="universeBadge" class="badge bg-dark border border-secondary px-3 py-2">Universe: —</span>
    </div>
  </div>

  <!-- TODAY'S INTRADAY LEVELS (from level_alerts.log) -->
  <div class="card border border-warning mb-3">
    <div class="card-header d-flex justify-content-between align-items-center">
      <span><i class="bi bi-rulers me-2 text-warning"></i>Today's NIFTY / BANKNIFTY Levels &amp; Crosses (same as Telegram)</span>
      <div class="d-flex gap-2 align-items-center">
        <small class="text-secondary" id="lvlUpdate">Updating…</small>
        <button class="btn btn-sm btn-outline-warning py-0" onclick="loadLevels()"><i class="bi bi-arrow-clockwise"></i></button>
      </div>
    </div>
    <div class="card-body p-2">
      <div class="row g-2">
        <div class="col-lg-7"><pre id="lvlSheet" class="small mb-0 p-2 bg-black text-light" style="max-height:340px;overflow:auto;white-space:pre-wrap;">Waiting for the 09:31 level sheet…</pre></div>
        <div class="col-lg-5"><pre id="lvlCrosses" class="small mb-0 p-2 bg-black text-warning" style="max-height:340px;overflow:auto;white-space:pre-wrap;">No level crosses yet</pre></div>
      </div>
      <div class="text-secondary small mt-1">Levels, not predictions — direction after a cross tested ~50/50. Not a buy/sell call.</div>
    </div>
  </div>

  <!-- LIVE PAPER TRADING MONITOR -->
  <div class="card border border-info mb-3">
    <div class="card-header d-flex justify-content-between align-items-center">
      <span><i class="bi bi-broadcast me-2 text-success"></i>Live Automated Paper Trading Monitor (MCX + NIFTY + BANKNIFTY + SENSEX + Swings)</span>
      <div class="d-flex gap-2 align-items-center">
        <span id="paperSessionWindow" class="badge bg-dark border border-secondary">Checking…</span>
        <small class="text-secondary" id="paperLastUpdate">Updating…</small>
        <button class="btn btn-sm btn-outline-info py-0" onclick="loadPaperStatus()"><i class="bi bi-arrow-clockwise"></i></button>
      </div>
    </div>
    <div class="card-body p-3">
      <div class="row g-2 mb-3">
        <div class="col-6 col-md-2">
          <div class="stat-box"><div class="text-muted small">Wins / Losses</div><div class="stat-val" id="pWinLoss">0W / 0L</div></div>
        </div>
        <div class="col-6 col-md-2">
          <div class="stat-box"><div class="text-muted small">Win Rate</div><div class="stat-val" id="pWinRate">0.0%</div></div>
        </div>
        <div class="col-6 col-md-2">
          <div class="stat-box"><div class="text-muted small">Realized Paper P&L</div><div class="stat-val" id="pTotalPnl">₹0.00</div></div>
        </div>
        <div class="col-6 col-md-2">
          <div class="stat-box"><div class="text-muted small">Active Trades</div><div class="stat-val" id="pActiveCount">0</div></div>
        </div>
        <div class="col-12 col-md-4">
          <div class="stat-box text-start px-3" style="font-size:0.78rem;" id="pLiveQuotes">
            <div class="text-muted">Waiting for live MCX quotes…</div>
          </div>
        </div>
      </div>

      <div class="row g-3">
        <div class="col-lg-6">
          <h6 class="small text-info mb-2"><i class="bi bi-lightning-charge me-1"></i>Active Paper Positions</h6>
          <div class="table-responsive" style="max-height:200px;">
            <table class="table table-dark table-striped table-sm small mb-0">
              <thead><tr><th>Engine</th><th>Symbol</th><th>Side</th><th>Entry CMP</th><th>SL</th><th>Target</th><th>CMP / Float ₹</th></tr></thead>
              <tbody id="pActiveBody"><tr><td colspan="7" class="text-center text-muted">No active positions open right now</td></tr></tbody>
            </table>
          </div>
        </div>
        <div class="col-lg-6">
          <h6 class="small text-warning mb-2"><i class="bi bi-journal-check me-1"></i>Closed Paper Trades (Saved to CSV)</h6>
          <div class="table-responsive" style="max-height:200px;">
            <table class="table table-dark table-striped table-sm small mb-0">
              <thead><tr><th>Engine</th><th>Symbol</th><th>Side</th><th>Entry → Exit</th><th>Pts</th><th>Net ₹</th><th>Reason</th></tr></thead>
              <tbody id="pClosedBody"><tr><td colspan="7" class="text-center text-muted">No closed paper trades recorded yet</td></tr></tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  </div>

  <div class="row g-3">
    <!-- LEFT COLUMN -->
    <div class="col-xl-4">

      <!-- 1. Login -->
      <div class="card">
        <div class="card-header"><i class="bi bi-shield-lock me-2"></i>1. Angel One SmartAPI Login</div>
        <div class="card-body p-3">
          <div class="mb-2">
            <label class="form-label">API Key</label>
            <input class="form-control form-control-sm" id="apiKey" value="__API_KEY__">
          </div>
          <div class="row g-2 mb-2">
            <div class="col-6">
              <label class="form-label">Client ID</label>
              <input class="form-control form-control-sm" id="clientCode" value="__CLIENT_CODE__">
            </div>
            <div class="col-6">
              <label class="form-label">MPIN</label>
              <input type="password" class="form-control form-control-sm" id="pin" value="__PIN__">
            </div>
          </div>
          <div class="mb-3">
            <label class="form-label">TOTP Secret (Base32 from Authenticator)</label>
            <input type="password" class="form-control form-control-sm" id="totpSecret" value="__TOTP_SECRET__">
          </div>
          <button class="btn btn-primary btn-sm w-100" onclick="doLogin()">
            <i class="bi bi-box-arrow-in-right me-1"></i>Authenticate & Load Universe
          </button>
          <div id="loginMsg" class="mt-2 small"></div>
        </div>
      </div>

      <!-- 2. Strategy Config -->
      <div class="card">
        <div class="card-header"><i class="bi bi-sliders me-2"></i>2. Strategy Parameters</div>
        <div class="card-body p-3">
          <div class="row g-2 mb-2">
            <div class="col-6">
              <label class="form-label">Base Bars (lookback)</label>
              <input type="number" class="form-control form-control-sm" id="baseBars" value="20">
            </div>
            <div class="col-6">
              <label class="form-label">Base Range (ATR mult)</label>
              <input type="number" step="0.5" class="form-control form-control-sm" id="baseRangeAtr" value="6.0">
            </div>
          </div>
          <div class="row g-2 mb-2">
            <div class="col-6">
              <label class="form-label">Volume Multiplier (x)</label>
              <input type="number" step="0.5" class="form-control form-control-sm" id="volMult" value="3.0">
            </div>
            <div class="col-6">
              <label class="form-label">Min Candle Body (%)</label>
              <input type="number" step="0.05" class="form-control form-control-sm" id="bodyMin" value="0.60">
            </div>
          </div>
          <div class="row g-2 mb-2">
            <div class="col-6">
              <label class="form-label">Min Day Chg (%)</label>
              <input type="number" step="0.5" class="form-control form-control-sm" id="minChg" value="1.0">
            </div>
            <div class="col-6">
              <label class="form-label">Max VWAP Ext (%)</label>
              <input type="number" step="0.5" class="form-control form-control-sm" id="extMax" value="2.5">
            </div>
          </div>
          <div class="row g-2 mb-3">
            <div class="col-6">
              <label class="form-label">SL (ATR mult)</label>
              <input type="number" step="0.5" class="form-control form-control-sm" id="slAtr" value="2.5">
            </div>
            <div class="col-6">
              <label class="form-label">Target (R multiple)</label>
              <input type="number" step="0.5" class="form-control form-control-sm" id="targetR" value="2.0">
            </div>
          </div>
          <div class="row g-2 mb-2">
            <div class="col-6">
              <label class="form-label">Cost per Trade (₹)</label>
              <input type="number" class="form-control form-control-sm" id="costPerTrade" value="40">
            </div>
            <div class="col-6">
              <label class="form-label">Lookback (Days to Fetch)</label>
              <input type="number" class="form-control form-control-sm" id="daysToFetch" value="30">
            </div>
          </div>
          <div class="form-check form-switch mb-2">
            <input class="form-check-input" type="checkbox" id="filterCloseInsideBase" checked>
            <label class="form-check-label small" for="filterCloseInsideBase"><strong>Entry Filter:</strong> Skip if next bar closes inside base</label>
          </div>
          <div class="form-check form-switch mb-3">
            <input class="form-check-input" type="checkbox" id="earlyExitOnReentry" checked>
            <label class="form-check-label small" for="earlyExitOnReentry"><strong>Early Exit:</strong> Cut trade if candle closes inside base</label>
          </div>
          <button class="btn btn-success w-100 fw-bold py-2" onclick="runBacktest()">
            <i class="bi bi-play-fill me-1"></i>Run Backtest + ML on All Loaded Symbols
          </button>
        </div>
      </div>

      <!-- Activity Log -->
      <div class="card">
        <div class="card-header"><i class="bi bi-terminal me-2"></i>Activity Log</div>
        <div class="card-body p-2">
          <div id="log"></div>
        </div>
      </div>

    </div>

    <!-- RIGHT COLUMN -->
    <div class="col-xl-8">

      <!-- Universe / Symbol Selector -->
      <div class="card">
        <div class="card-header d-flex justify-content-between align-items-center">
          <span><i class="bi bi-list-ul me-2"></i>3. Universe — Select Symbols to Backtest</span>
          <div class="d-flex gap-2">
            <button class="btn btn-sm btn-outline-info" onclick="selectTop20()">Top 20</button>
            <button class="btn btn-sm btn-outline-warning" onclick="selectTop50()">Top 50</button>
            <button class="btn btn-sm btn-outline-light" onclick="selectAll()">All</button>
            <button class="btn btn-sm btn-outline-secondary" onclick="clearAll()">None</button>
            <button class="btn btn-sm btn-warning" onclick="fetchSelected()">
              <i class="bi bi-cloud-arrow-down me-1"></i>Fetch Data
            </button>
          </div>
        </div>
        <div class="card-body p-2" style="max-height:220px;overflow-y:auto;">
          <div id="universeGrid" class="d-flex flex-wrap gap-1 p-1">
            <span class="text-secondary small">Log in to load universe…</span>
          </div>
        </div>
        <div id="fetchProgress" class="d-none">
          <div class="progress-line"></div>
          <div class="text-center text-secondary small py-1" id="fetchStatus">Fetching…</div>
        </div>
      </div>

      <!-- Validation -->
      <div class="card">
        <div class="card-header d-flex justify-content-between">
          <span><i class="bi bi-clipboard-check me-2"></i>Data Validation & Quality</span>
          <span id="valBadge" class="badge bg-secondary">—</span>
        </div>
        <div class="card-body py-2 small" id="valOutput">Load data to validate…</div>
      </div>

      <!-- Scorecard -->
      <div class="card">
        <div class="card-header"><i class="bi bi-trophy me-2"></i>Backtest Results</div>
        <div class="card-body">
          <div class="row g-2 mb-3">
            <div class="col-4 col-md-2">
              <div class="stat-box"><div class="text-muted small">Trades</div><div class="stat-val" id="sTrades">—</div></div>
            </div>
            <div class="col-4 col-md-2">
              <div class="stat-box"><div class="text-muted small">Win %</div><div class="stat-val" id="sWin">—</div></div>
            </div>
            <div class="col-4 col-md-2">
              <div class="stat-box"><div class="text-muted small">Profit Factor</div><div class="stat-val" id="sPF">—</div></div>
            </div>
            <div class="col-6 col-md-3">
              <div class="stat-box"><div class="text-muted small">Net P&L (₹)</div><div class="stat-val" id="sPnL">—</div></div>
            </div>
            <div class="col-6 col-md-3">
              <div class="stat-box"><div class="text-muted small">Max Drawdown</div><div class="stat-val neg" id="sDD">—</div></div>
            </div>
          </div>

          <!-- Tabs -->
          <ul class="nav nav-pills mb-2" id="tabs">
            <li class="nav-item"><button class="nav-link active small" data-bs-toggle="pill" data-bs-target="#tabTrades">Executed Trades</button></li>
            <li class="nav-item"><button class="nav-link small" data-bs-toggle="pill" data-bs-target="#tabWF">70/30 Walk-Forward Split</button></li>
            <li class="nav-item"><button class="nav-link small" data-bs-toggle="pill" data-bs-target="#tabML">ML Analysis</button></li>
          </ul>

          <div class="tab-content">
            <div class="tab-pane fade show active" id="tabTrades">
              <div class="table-responsive" style="max-height:340px;">
                <table class="table table-dark table-striped table-sm small mb-0">
                  <thead class="sticky-top">
                    <tr>
                      <th>Symbol</th><th>Entry Time</th><th>Side</th><th>Entry</th>
                      <th>Exit Time</th><th>Exit</th><th>Gross R</th><th>Net R</th>
                      <th>Slip (pts)</th><th>Cost (₹)</th><th>Net ₹</th><th>Reason</th>
                    </tr>
                  </thead>
                  <tbody id="tradeBody"><tr><td colspan="12" class="text-center text-muted">No results yet</td></tr></tbody>
                </table>
              </div>
              <button class="btn btn-sm btn-outline-secondary mt-2" onclick="downloadCSV()">
                <i class="bi bi-download me-1"></i>Download trades.csv
              </button>
            </div>
            <div class="tab-pane fade" id="tabWF">
              <div id="wfOut"><div class="text-secondary small text-center py-4">Run backtest to evaluate 70/30 In-Sample vs Out-of-Sample split…</div></div>
            </div>
            <div class="tab-pane fade" id="tabML">
              <div id="mlOut"><div class="text-secondary small text-center py-4">Run backtest to trigger ML model training…</div></div>
            </div>
          </div>
        </div>
      </div>

    </div>
  </div>
</div>
<script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
<script>
let allTrades = [];

function log(msg, cls='text-secondary') {
  const d = document.getElementById('log');
  d.innerHTML += `<div class="${cls}">[${new Date().toLocaleTimeString()}] ${msg}</div>`;
  d.scrollTop = d.scrollHeight;
}

async function doLogin() {
  const btn = event.target;
  btn.disabled = true; btn.innerText = 'Logging in…';
  const r = await fetch('/api/login', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({
      api_key: document.getElementById('apiKey').value,
      client_code: document.getElementById('clientCode').value,
      pin: document.getElementById('pin').value,
      totp_secret: document.getElementById('totpSecret').value
    })
  });
  const d = await r.json();
  btn.disabled = false; btn.innerHTML = '<i class="bi bi-box-arrow-in-right me-1"></i>Authenticate & Load Universe';
  if (d.status) {
    document.getElementById('loginBadge').className = 'badge bg-success px-3 py-2';
    document.getElementById('loginBadge').innerText = '✓ Logged In';
    document.getElementById('loginMsg').innerHTML = '<span class="text-success">✓ Login successful. Loading universe…</span>';
    log('Angel One login successful', 'text-success');
    loadUniverse();
  } else {
    document.getElementById('loginMsg').innerHTML = `<span class="text-danger">✗ ${d.message}</span>`;
    log('Login failed: ' + d.message, 'text-danger');
  }
}

async function loadUniverse() {
  const r = await fetch('/api/universe');
  const d = await r.json();
  if (!d.status) { log('Universe load failed: ' + d.message, 'text-danger'); return; }
  document.getElementById('universeBadge').innerText = `Universe: ${d.count} F&O stocks`;
  renderUniverse(d.stocks);
  log(`Loaded ${d.count} F&O stocks`, 'text-info');
}

function renderUniverse(stocks) {
  const g = document.getElementById('universeGrid');
  // Group by category
  const groups = {};
  stocks.forEach(s => {
    const cat = s.category || 'Other';
    if (!groups[cat]) groups[cat] = [];
    groups[cat].push(s);
  });
  let html = '';
  for (const [cat, items] of Object.entries(groups)) {
    const badgeCls = cat.startsWith('MCX') ? 'badge-mcx' : (cat.startsWith('Index') ? 'badge-idx' : 'badge-nse');
    html += `<div class="w-100 mt-1 mb-1"><span class="badge ${badgeCls} me-1">${cat}</span><small class="text-secondary">(${items.length})</small></div>`;
    html += items.map(s =>
      `<div class="form-check form-check-inline m-0">
        <input class="form-check-input sym-chk" type="checkbox" id="sym_${s.name}" value="${s.name}" data-token="${s.token}" data-exchange="${s.exchange || 'NSE'}">
        <label class="form-check-label small" for="sym_${s.name}">${s.name}</label>
      </div>`
    ).join('');
  }
  g.innerHTML = html;
}

function selectAll() { document.querySelectorAll('.sym-chk').forEach(c => c.checked = true); }
function clearAll()  { document.querySelectorAll('.sym-chk').forEach(c => c.checked = false); }
function selectTop20() {
  clearAll();
  const all = Array.from(document.querySelectorAll('.sym-chk'));
  all.slice(0, 20).forEach(c => c.checked = true);
}
function selectTop50() {
  clearAll();
  const all = Array.from(document.querySelectorAll('.sym-chk'));
  all.slice(0, 50).forEach(c => c.checked = true);
}

function getSelected() {
  return Array.from(document.querySelectorAll('.sym-chk:checked')).map(c => ({
    name: c.value, token: c.dataset.token, exchange: c.dataset.exchange || 'NSE'
  }));
}

async function fetchSelected() {
  const sel = getSelected();
  if (!sel.length) { alert('Select at least one stock'); return; }
  const days = parseInt(document.getElementById('daysToFetch').value) || 30;
  document.getElementById('fetchProgress').classList.remove('d-none');
  const statusEl = document.getElementById('fetchStatus');
  log(`Fetching ${days} days of 5m candles for ${sel.length} symbols…`, 'text-warning');
  let loaded = 0;
  for (const s of sel) {
    statusEl.innerText = `Fetching ${s.name} (${loaded+1}/${sel.length})…`;
    const r = await fetch(`/api/fetch_symbol?name=${encodeURIComponent(s.name)}&token=${s.token}&exchange=${s.exchange}&days=${days}`);
    const d = await r.json();
    if (d.status) {
      loaded++;
      log(`✓ ${s.name}: ${d.rows} bars clean`, 'text-success');
    } else {
      log(`✗ ${s.name}: ${d.message}`, 'text-danger');
    }
    await new Promise(res => setTimeout(res, 450)); // rate limit protection
  }
  document.getElementById('fetchProgress').classList.add('d-none');
  log(`Fetch complete: ${loaded}/${sel.length} symbols ready`, 'text-info');
  showValidation();
}

async function showValidation() {
  const r = await fetch('/api/validate');
  const d = await r.json();
  const badge = document.getElementById('valBadge');
  badge.className = d.passed ? 'badge badge-pass' : 'badge badge-fail';
  badge.innerText = d.passed ? 'PASS' : 'ISSUES';
  document.getElementById('valOutput').innerHTML = d.html;
}

async function runBacktest() {
  const cfg = {
    base_bars: parseInt(document.getElementById('baseBars').value),
    base_range_atr: parseFloat(document.getElementById('baseRangeAtr').value),
    vol_mult: parseFloat(document.getElementById('volMult').value),
    body_min: parseFloat(document.getElementById('bodyMin').value),
    min_chg: parseFloat(document.getElementById('minChg').value),
    ext_max: parseFloat(document.getElementById('extMax').value),
    sl_atr: parseFloat(document.getElementById('slAtr').value),
    target_r: parseFloat(document.getElementById('targetR').value),
    cost: parseFloat(document.getElementById('costPerTrade').value),
    filter_close_inside_base: document.getElementById('filterCloseInsideBase').checked,
    early_exit_on_reentry: document.getElementById('earlyExitOnReentry').checked,
  };
  log('Running backtest with walk-forward split…', 'text-warning');
  const r = await fetch('/api/run_backtest', {
    method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(cfg)
  });
  const d = await r.json();
  if (!d.status) { log('Backtest error: ' + d.message, 'text-danger'); return; }

  const s = d.summary;
  document.getElementById('sTrades').innerText = s['Total Trades'];
  document.getElementById('sWin').innerText = s['Win Rate (%)'] + '%';
  document.getElementById('sPF').innerText = s['Profit Factor'];
  const pnl = s['Net P&L (Rs)'];
  const pnlEl = document.getElementById('sPnL');
  pnlEl.innerText = '₹' + pnl;
  pnlEl.className = 'stat-val ' + (pnl >= 0 ? 'pos' : 'neg');
  document.getElementById('sDD').innerText = '₹' + s['Max Drawdown (Rs)'];

  allTrades = d.trades;
  renderTrades(d.trades);
  renderWalkForward(d.walk_forward);
  renderML(d.ml);
  log(`Done: ${s['Total Trades']} trades | Win ${s['Win Rate (%)']}% | PF ${s['Profit Factor']} | Net ₹${pnl}`, 'text-success');
}

function renderTrades(trades) {
  const tb = document.getElementById('tradeBody');
  if (!trades.length) { tb.innerHTML = '<tr><td colspan="12" class="text-center text-muted">No signals found — try adjusting filters or loading more symbols</td></tr>'; return; }
  tb.innerHTML = trades.map(t => {
    const pnlCls = t.net_pnl_rs >= 0 ? 'text-success' : 'text-danger';
    const sideCls = t.side === 'LONG' ? 'bg-primary' : 'bg-warning text-dark';
    const grossR = (t.gross_r !== undefined) ? t.gross_r + 'R' : t.r_multiple + 'R';
    const netR = (t.net_r !== undefined) ? t.net_r + 'R' : t.r_multiple + 'R';
    const slip = t.slippage_pts !== undefined ? t.slippage_pts : '—';
    const cost = t.cost_rs !== undefined ? '₹' + t.cost_rs : '₹40';
    return `<tr>
      <td><strong>${t.symbol}</strong></td>
      <td>${t.entry_time}</td>
      <td><span class="badge ${sideCls}">${t.side}</span></td>
      <td>${t.entry_price}</td>
      <td>${t.exit_time}</td>
      <td>${t.exit_price}</td>
      <td><span class="badge bg-dark border border-secondary">${grossR}</span></td>
      <td class="${pnlCls} fw-bold">${netR}</td>
      <td class="text-secondary small">${slip}</td>
      <td class="text-secondary small">${cost}</td>
      <td class="${pnlCls} fw-bold">₹${t.net_pnl_rs}</td>
      <td><span class="badge bg-secondary">${t.exit_reason}</span></td>
    </tr>`;
  }).join('');
}

function renderWalkForward(wf) {
  const div = document.getElementById('wfOut');
  if (!wf || !wf.in_sample || !wf.out_of_sample) {
    div.innerHTML = '<div class="alert alert-secondary small">Walk-forward evaluation requires completed backtest.</div>'; return;
  }
  const sIn = wf.in_sample;
  const sOut = wf.out_of_sample;
  const robBadge = wf.robust ? '<span class="badge bg-success px-3 py-2 fs-6">ROBUST (Both Halves Profitable)</span>' : '<span class="badge bg-danger px-3 py-2 fs-6">NOT ROBUST (Failed in One Half)</span>';
  div.innerHTML = `
    <div class="d-flex align-items-center justify-content-between mb-3 p-2 bg-dark rounded border border-secondary">
      <div><strong>Walk-Forward Split Validation (70% Train / 30% Test Untouched)</strong></div>
      <div>${robBadge}</div>
    </div>
    <div class="row g-3">
      <div class="col-md-6">
        <div class="card border border-info">
          <div class="card-header bg-dark text-info">In-Sample 70% (Tuning / Historical)</div>
          <div class="card-body p-3">
            <div class="row g-2">
              <div class="col-6"><div class="stat-box"><div class="text-muted small">Trades</div><div class="stat-val">${sIn['Total Trades'] || 0}</div></div></div>
              <div class="col-6"><div class="stat-box"><div class="text-muted small">Win Rate</div><div class="stat-val">${sIn['Win Rate (%)'] || 0}%</div></div></div>
              <div class="col-6"><div class="stat-box"><div class="text-muted small">Profit Factor</div><div class="stat-val">${sIn['Profit Factor'] || 0}</div></div></div>
              <div class="col-6"><div class="stat-box"><div class="text-muted small">Net P&L</div><div class="stat-val ${(sIn['Net P&L (Rs)']||0)>=0?'pos':'neg'}">₹${sIn['Net P&L (Rs)'] || 0}</div></div></div>
            </div>
          </div>
        </div>
      </div>
      <div class="col-md-6">
        <div class="card border border-warning">
          <div class="card-header bg-dark text-warning">Out-of-Sample 30% (Untouched Test)</div>
          <div class="card-body p-3">
            <div class="row g-2">
              <div class="col-6"><div class="stat-box"><div class="text-muted small">Trades</div><div class="stat-val">${sOut['Total Trades'] || 0}</div></div></div>
              <div class="col-6"><div class="stat-box"><div class="text-muted small">Win Rate</div><div class="stat-val">${sOut['Win Rate (%)'] || 0}%</div></div></div>
              <div class="col-6"><div class="stat-box"><div class="text-muted small">Profit Factor</div><div class="stat-val">${sOut['Profit Factor'] || 0}</div></div></div>
              <div class="col-6"><div class="stat-box"><div class="text-muted small">Net P&L</div><div class="stat-val ${(sOut['Net P&L (Rs)']||0)>=0?'pos':'neg'}">₹${sOut['Net P&L (Rs)'] || 0}</div></div></div>
            </div>
          </div>
        </div>
      </div>
    </div>
  `;
}

function renderML(ml) {
  const div = document.getElementById('mlOut');
  if (ml.status !== 'SUCCESS') {
    div.innerHTML = `<div class="alert alert-secondary small">${ml.status}</div>`; return;
  }
  div.innerHTML = `
  <div class="row g-2 mb-3">
    <div class="col-md-4"><div class="stat-box"><div class="text-muted small">Random Forest Accuracy</div><div class="stat-val text-info">${ml.rf_accuracy_pct}%</div></div></div>
    <div class="col-md-4"><div class="stat-box"><div class="text-muted small">RF Win Precision</div><div class="stat-val text-success">${ml.rf_precision_pct}%</div></div></div>
    <div class="col-md-4"><div class="stat-box"><div class="text-muted small">Gradient Boosting Acc</div><div class="stat-val text-warning">${ml.gb_accuracy_pct}%</div></div></div>
  </div>
  <div class="small text-muted mb-2">Signals: ${ml.win_samples} wins / ${ml.loss_samples} losses used for training</div>
  <h6 class="small">Top Predictive Features (Random Forest Importances):</h6>
  <table class="table table-sm table-dark small">
    <thead><tr><th>Feature</th><th>Importance</th></tr></thead>
    <tbody>${ml.feature_importances.map(f =>
      `<tr><td><code>${f.feature}</code></td><td>${f.importance_pct}%</td></tr>`
    ).join('')}</tbody>
  </table>`;
}

function downloadCSV() {
  if (!allTrades.length) { alert('No trades to download'); return; }
  const cols = ['symbol','entry_time','side','entry_price','exit_time','exit_price','r_multiple','net_pnl_rs','exit_reason'];
  const csv = [cols.join(','), ...allTrades.map(t => cols.map(c => t[c]).join(','))].join('\\n');
  const a = document.createElement('a');
  a.href = 'data:text/csv;charset=utf-8,' + encodeURIComponent(csv);
  a.download = 'base_breakout_trades.csv';
  a.click();
}

async function loadPaperStatus() {
  try {
    const r = await fetch('/api/paper_status');
    const d = await r.json();
    if (!d.status) return;

    const sb = d.scoreboard || {wins: 0, losses: 0, win_rate: 0, total_pnl: 0};
    document.getElementById('pWinLoss').innerText = `${sb.wins}W / ${sb.losses}L`;
    document.getElementById('pWinRate').innerText = `${sb.win_rate.toFixed(1)}%`;
    const pnlEl = document.getElementById('pTotalPnl');
    pnlEl.innerText = `₹${sb.total_pnl >= 0 ? '+' : ''}${sb.total_pnl.toFixed(2)}`;
    pnlEl.className = 'stat-val ' + (sb.total_pnl >= 0 ? 'pos' : 'neg');

    document.getElementById('paperSessionWindow').innerText = d.session_status || 'Monitoring';
    document.getElementById('paperLastUpdate').innerText = `Updated: ${new Date().toLocaleTimeString()}`;

    // Live MCX quotes
    const quotes = (d.mcx_state && d.mcx_state.live_quotes) ? d.mcx_state.live_quotes : {};
    const qKeys = Object.keys(quotes);
    if (qKeys.length) {
      document.getElementById('pLiveQuotes').innerHTML = qKeys.map(sym => {
        const q = quotes[sym];
        const stCls = q.st === 'BULL' ? 'text-success' : 'text-danger';
        return `<div><strong>${sym}:</strong> <span class="text-info">₹${q.price}</span> | <span class="${stCls} fw-bold">${q.st}</span> | VWAP: ₹${q.vwap} | MACD: ${q.macd_hist >= 0 ? '+' : ''}${q.macd_hist} <small class="text-muted">(${q.updated_at})</small></div>`;
      }).join('');
    }

    // Active positions
    const activeRows = d.active_positions || [];
    document.getElementById('pActiveCount').innerText = activeRows.length;
    const actBody = document.getElementById('pActiveBody');
    if (!activeRows.length) {
      actBody.innerHTML = '<tr><td colspan="7" class="text-center text-muted">No active positions open right now</td></tr>';
    } else {
      actBody.innerHTML = activeRows.map(p => {
        const fCls = p.float_pnl >= 0 ? 'text-success' : 'text-danger';
        return `<tr>
          <td><span class="badge bg-info text-dark">${p.engine}</span></td>
          <td><strong>${p.symbol}</strong></td>
          <td><span class="badge ${p.side==='BUY'?'bg-success':'bg-danger'}">${p.side} (${p.lots}x)</span></td>
          <td>${p.entry_price}</td>
          <td class="text-danger">${p.stop_loss}</td>
          <td class="text-success">${p.target_price || 'Trail'}</td>
          <td class="${fCls} fw-bold">${p.cmp} (₹${p.float_pnl >= 0 ? '+' : ''}${p.float_pnl})</td>
        </tr>`;
      }).join('');
    }

    // Closed trades
    const closedRows = d.all_paper_trades || [];
    const clsBody = document.getElementById('pClosedBody');
    if (!closedRows.length) {
      clsBody.innerHTML = '<tr><td colspan="7" class="text-center text-muted">No closed paper trades recorded yet</td></tr>';
    } else {
      clsBody.innerHTML = closedRows.map(t => {
        const pCls = t.net_rs >= 0 ? 'text-success' : 'text-danger';
        return `<tr>
          <td><span class="badge bg-secondary">${t.engine}</span></td>
          <td><strong>${t.symbol}</strong></td>
          <td>${t.side}</td>
          <td>${t.entry_price} → ${t.exit_price}</td>
          <td>${t.pts >= 0 ? '+' : ''}${t.pts}</td>
          <td class="${pCls} fw-bold">₹${t.net_rs >= 0 ? '+' : ''}${t.net_rs}</td>
          <td><span class="badge bg-dark border border-secondary">${t.exit_reason}</span></td>
        </tr>`;
      }).join('');
    }
  } catch (e) {
    console.error('loadPaperStatus error', e);
  }
}

loadPaperStatus();
setInterval(loadPaperStatus, 5000);
async function loadLevels() {
  try {
    const r = await fetch('/api/levels');
    const j = await r.json();
    document.getElementById('lvlSheet').textContent = j.sheet || 'Waiting for the 09:31 level sheet…';
    document.getElementById('lvlCrosses').textContent = (j.crosses && j.crosses.length) ? j.crosses.slice().reverse().join('\\n') : 'No level crosses yet';
    document.getElementById('lvlUpdate').textContent = (j.running ? 'Live' : 'Not running') + ' · ' + new Date().toLocaleTimeString();
  } catch (e) { document.getElementById('lvlUpdate').textContent = 'Error loading levels'; }
}
loadLevels();
setInterval(loadLevels, 30000);
</script>
</body>
</html>""".replace("__API_KEY__", _API_KEY
    ).replace("__CLIENT_CODE__", _CLIENT_CODE
    ).replace("__PIN__", _PIN
    ).replace("__TOTP_SECRET__", _TOTP_SECRET)


@app.get("/", response_class=HTMLResponse)
async def index():
    return _build_html()


@app.post("/api/login")
async def api_login(payload: Dict[str, str]):
    api_key = payload.get("api_key", "").strip()
    client_code = payload.get("client_code", "").strip()
    pin = payload.get("pin", "").strip()
    totp_secret = payload.get("totp_secret", "").strip()
    if not all([api_key, client_code, pin, totp_secret]):
        return {"status": False, "message": "All fields are required."}
    client = SmartConnectClient(api_key=api_key)
    res = client.generate_session(client_code=client_code, pin=pin, totp_secret=totp_secret)
    if res.get("status"):
        session_state["smart_client"] = client
        # Pre-load universe
        try:
            uni = load_scrip_master(client)
            session_state["universe"] = uni
        except Exception as e:
            session_state["universe"] = []
        return {"status": True, "message": "Login successful"}
    return {"status": False, "message": res.get("message", "Login failed")}


@app.get("/api/universe")
async def api_universe():
    uni = session_state.get("universe", [])
    if not uni:
        client = session_state.get("smart_client")
        if not client:
            return {"status": False, "message": "Not logged in."}
        try:
            uni = load_scrip_master(client)
            session_state["universe"] = uni
        except Exception as e:
            return {"status": False, "message": str(e)}
    return {"status": True, "count": len(uni), "stocks": uni}


@app.get("/api/fetch_symbol")
async def api_fetch_symbol(name: str, token: str, exchange: str = "NSE", days: int = 30):
    client: Optional[SmartConnectClient] = session_state.get("smart_client")
    if not client or not client.jwt_token:
        return {"status": False, "message": "Not logged in."}
    try:
        df = fetch_5m_candles(client, token=token, exchange=exchange, days=days)
        if df is None or df.empty:
            return {"status": False, "message": "No data returned"}
        session_state["symbol_dfs"][name] = df
        session_state["symbol_exchanges"][name] = exchange
        # Save to data dir
        df.to_csv(DATA_DIR / f"bb_{name}.csv", index=False)
        return {"status": True, "rows": len(df), "name": name}
    except Exception as e:
        return {"status": False, "message": str(e)}


@app.get("/api/validate")
async def api_validate():
    dfs = session_state.get("symbol_dfs", {})
    if not dfs:
        return {"passed": False, "html": "<span class='text-secondary'>No data loaded yet.</span>"}
    exchanges = session_state.get("symbol_exchanges", {})
    report = validate_multi_symbols(dfs, exchanges=exchanges)
    checks_html = "".join(
        f"<div class='col-md-6'>"
        f"{'<i class=\"bi bi-check-circle-fill text-success\"></i>' if c['passed'] else '<i class=\"bi bi-x-circle-fill text-danger\"></i>'} "
        f"<strong>{c['check']}</strong>: <span class='text-secondary'>{c['detail']}</span></div>"
        for c in report["checks"]
    )
    s = report.get("summary", {})
    summary_line = (
        f"<div class='mb-2'><strong>Symbols Loaded:</strong> {s.get('symbols_count', len(dfs))} | "
        f"<strong>Total Clean Rows:</strong> {s.get('rows','?')} | "
        f"<strong>Close Range:</strong> ₹{s.get('min_close','?')} – ₹{s.get('max_close','?')}</div>"
    )
    return {"passed": report["passed"], "html": summary_line + f"<div class='row g-1'>{checks_html}</div>"}


@app.post("/api/run_backtest")
async def api_run_backtest(params: Dict[str, Any]):
    dfs = session_state.get("symbol_dfs", {})
    if not dfs:
        return {"status": False, "message": "No candle data loaded. Fetch data first."}

    cfg = StrategyConfig(
        base_bars=int(params.get("base_bars", 20)),
        base_range_atr=float(params.get("base_range_atr", 6.0)),
        vol_mult=float(params.get("vol_mult", 3.0)),
        body_min=float(params.get("body_min", 0.60)),
        min_chg_pct=float(params.get("min_chg", 1.0)),
        ext_max_pct=float(params.get("ext_max", 2.5)),
        sl_atr_mult=float(params.get("sl_atr", 2.5)),
        target_r_multiple=float(params.get("target_r", 2.0)),
        cost_per_trade_rs=float(params.get("cost", 40.0)),
        filter_close_inside_base=bool(params.get("filter_close_inside_base", True)),
        early_exit_on_reentry=bool(params.get("early_exit_on_reentry", True)),
    )

    all_trades = []
    for name, df in dfs.items():
        try:
            trades, _ = backtest_single_symbol(df, symbol=name, cfg=cfg)
            all_trades.extend(trades)
        except Exception as e:
            pass

    # Sort chronologically
    all_trades.sort(key=lambda t: t.entry_time)
    summary = generate_summary(all_trades)
    wf_result = run_walk_forward_backtest(all_trades, train_ratio=0.70)

    # ML evaluation on aggregated trades + first symbol df (feature extraction)
    first_df = next(iter(dfs.values()))
    ml_result = evaluate_ml_models(first_df, all_trades, train_ratio=0.70)

    trade_list = [
        {
            "symbol": t.symbol,
            "entry_time": t.entry_time.strftime("%Y-%m-%d %H:%M"),
            "exit_time": t.exit_time.strftime("%Y-%m-%d %H:%M"),
            "side": t.side,
            "entry_price": t.entry_price,
            "exit_price": t.exit_price,
            "sl_price": t.sl_price,
            "target_price": t.target_price,
            "gross_r": getattr(t, "gross_r", t.r_multiple),
            "net_r": getattr(t, "net_r", t.r_multiple),
            "slippage_pts": getattr(t, "slippage_pts", 0.0),
            "cost_rs": getattr(t, "cost_rs", 40.0),
            "gross_pnl_rs": getattr(t, "gross_pnl_rs", t.net_pnl_rs),
            "net_pnl_rs": t.net_pnl_rs,
            "exit_reason": t.exit_reason,
            "r_multiple": t.r_multiple,
        }
        for t in all_trades
    ]

    return {
        "status": True,
        "summary": summary,
        "walk_forward": wf_result,
        "trades": trade_list,
        "ml": ml_result,
    }


@app.get("/api/levels")
async def api_levels():
    """Today's level sheet + level-cross alerts, read from logs/level_alerts.log (written by LevelAlerts task)."""
    import re
    from datetime import datetime as _dt
    log = Path(__file__).resolve().parents[2] / "logs" / "level_alerts.log"
    today = _dt.now().strftime("%Y-%m-%d")
    sheet, crosses, last_ts = "", [], None
    if log.exists():
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        block, cur = None, None          # block = lines of the latest sheet being collected
        for ln in lines:
            m = re.match(r"\[(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2})\] (.*)", ln)
            if m:
                cur = m.group(1)
                block = None
                if cur != today:
                    continue
                last_ts, msg = m.group(2), m.group(3)
                if "INTRADAY LEVEL SHEET" in msg:
                    block = [msg]
                elif "crossed" in msg:
                    crosses.append(f"{m.group(2)[:5]}  {msg.lstrip('⚡ ').strip()}")
            elif cur == today and block is not None and not ln.startswith("Level cross only"):
                block.append(ln)
            if block is not None:
                sheet = "\n".join(block)
    running = bool(last_ts) and _dt.now().strftime("%H:%M") <= "15:31"
    return {"sheet": sheet, "crosses": crosses, "running": running, "last_log": last_ts}


@app.get("/api/paper_status")
async def api_paper_status():
    paper_dir = PROJECT_ROOT / "data" / "paper_trades"
    nse_state_path = paper_dir / "trader_state.json"
    mcx_state_path = paper_dir / "mcx_state.json"

    nse_state = {}
    if nse_state_path.exists():
        try:
            nse_state = json.loads(nse_state_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    mcx_state = {}
    if mcx_state_path.exists():
        try:
            mcx_state = json.loads(mcx_state_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    # Active positions across MCX & NSE
    active_positions = []
    quotes = mcx_state.get("live_quotes", {})
    for sym, p in mcx_state.get("positions", {}).items():
        ep = float(p.get("entry_price", 0))
        cmp = float(quotes.get(sym, {}).get("price", ep))
        lots = int(p.get("lot_multiplier", 1))
        side = p.get("side", "BUY")
        # Lot #1 from entry, lot #2 (if pyramided) from its own fill price
        sign = 1.0 if side == "BUY" else -1.0
        pts = sign * (cmp - ep)
        pyr = float(p.get("pyramid_price", 0) or 0) if p.get("pyramid_added") else 0.0
        if pyr > 0:
            pts += sign * (cmp - pyr)
        float_pnl = round(pts * 10.0, 2)
        active_positions.append({
            "engine": "MCX",
            "symbol": sym,
            "side": side,
            "lots": lots,
            "entry_price": ep,
            "stop_loss": p.get("stop_loss", 0),
            "target_price": p.get("target_price", 0),
            "cmp": cmp,
            "float_pnl": float_pnl,
        })

    for sym, p in nse_state.get("swing_positions", {}).items():
        active_positions.append({
            "engine": "SWING",
            "symbol": sym,
            "side": "BUY",
            "lots": p.get("qty", 1),
            "entry_price": p.get("entry_price", 0),
            "stop_loss": p.get("stop_loss", 0),
            "target_price": round(float(p.get("entry_price", 0)) * 1.15, 2),
            "cmp": p.get("entry_price", 0),
            "float_pnl": 0.0,
        })

    # Closed trades across all paper CSVs
    all_paper_trades = []
    wins = 0
    losses = 0
    total_pnl = 0.0

    mcx_csv = paper_dir / "mcx_trades.csv"
    if mcx_csv.exists():
        try:
            df_m = pd.read_csv(mcx_csv)
            for _, row in df_m.iterrows():
                net_rs = float(row.get("net_rs", 0))
                total_pnl += net_rs
                if net_rs > 0:
                    wins += 1
                else:
                    losses += 1
                all_paper_trades.append({
                    "engine": "MCX",
                    "symbol": str(row.get("symbol", "")),
                    "side": str(row.get("side", "")),
                    "entry_price": round(float(row.get("entry_price", 0)), 1),
                    "exit_price": round(float(row.get("exit_price", 0)), 1),
                    "pts": round(float(row.get("pts", 0)), 1),
                    "net_rs": round(net_rs, 2),
                    "exit_reason": str(row.get("exit_reason", "")),
                    "exit_time": str(row.get("exit_time", "")),
                })
        except Exception:
            pass

    for csv_f in sorted(paper_dir.glob("trades_*.csv")):
        try:
            df_t = pd.read_csv(csv_f)
            for _, row in df_t.iterrows():
                net_rs = float(row.get("pnl_net", 0))
                total_pnl += net_rs
                if net_rs > 0:
                    wins += 1
                else:
                    losses += 1
                ep = float(row.get("entry_price", 0))
                xp = float(row.get("exit_price", 0))
                all_paper_trades.append({
                    "engine": str(row.get("engine", "NSE")),
                    "symbol": str(row.get("symbol", "")),
                    "side": str(row.get("side", "")),
                    "entry_price": round(ep, 2),
                    "exit_price": round(xp, 2),
                    "pts": round(xp - ep, 2),
                    "net_rs": round(net_rs, 2),
                    "exit_reason": str(row.get("exit_reason", "")),
                    "exit_time": str(row.get("exit_time", "")),
                })
        except Exception:
            pass

    all_paper_trades.sort(key=lambda x: x.get("exit_time", ""), reverse=True)
    total_trades = wins + losses
    win_rate = (wins / total_trades * 100.0) if total_trades > 0 else 0.0

    from zoneinfo import ZoneInfo
    now_ist = datetime.now(ZoneInfo("Asia/Kolkata"))
    now_hm = now_ist.strftime("%H:%M")
    if now_ist.weekday() >= 5:
        sess = "Weekend — Markets Closed"
    elif "09:15" <= now_hm <= "15:30":
        sess = "NSE/BSE LIVE + MCX Monitoring (MCX Entries Open 14:00 IST)" if now_hm < "14:00" else "NSE/BSE + MCX BOTH LIVE!"
    elif "14:00" <= now_hm <= "22:30":
        sess = "MCX ENTRY WINDOW LIVE (14:00 - 22:30 IST)"
    elif "22:30" < now_hm <= "23:30":
        sess = "MCX Monitoring (Auto Sq-Off 23:15)"
    elif "09:00" <= now_hm < "09:15":
        sess = "MCX Open (NSE opens 09:15 IST)"
    else:
        sess = "Markets Standby (Opens 09:00 IST)"

    return {
        "status": True,
        "state": nse_state,
        "mcx_state": mcx_state,
        "active_positions": active_positions,
        "all_paper_trades": all_paper_trades[:50],
        "scoreboard": {
            "wins": wins,
            "losses": losses,
            "total": total_trades,
            "win_rate": round(win_rate, 1),
            "total_pnl": round(total_pnl, 2),
        },
        "session_status": sess,
    }


if __name__ == "__main__":
    print("\n" + "=" * 65)
    print("  NSE F&O BASE BREAKOUT BACKTEST STUDIO")
    print("  URL: http://localhost:8090")
    print("=" * 65 + "\n")
    uvicorn.run(app, host="127.0.0.1", port=8090, log_level="info")
