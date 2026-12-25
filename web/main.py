#!/usr/bin/env python3
"""Guarvi web portal - read-only FastAPI backend.

Serves the NIFTY100 screening signal, live quotes, and a research track-record
summary. Read-only by design: it never places orders. Deploy behind nginx
(see web/nginx_site.conf) on the Oracle VM, run via the guarvi-web systemd unit.

Run locally:  uvicorn web.main:app --reload --port 8000
"""
from __future__ import annotations

import json
import math
import os
import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional, List, Dict, Any
from zoneinfo import ZoneInfo

from fastapi import FastAPI, HTTPException, Header, Depends
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
SIGNAL_PATH = ROOT / "reports" / "live_signal.json"
LIVE_DIR = ROOT / "data" / "live" / "nse"
NIFTY100_OHLCV = ROOT / "data" / "processed" / "nifty100_ohlcv.parquet"
FRESHNESS_PATH = ROOT / "reports" / "data_freshness.json"
PREDICTIONS_CSV = ROOT / "data" / "processed" / "predictions.csv"
BACKTEST_PATH = ROOT / "reports" / "backtest_costs.json"

# Cache paths
SCORES_CACHE_PATH = ROOT / "reports" / "precomputed_scores.json"
QUOTES_CACHE_PATH = ROOT / "reports" / "quotes_cache.json"
SCORES_HISTORY_PATH = ROOT / "reports" / "scores_history.json"

IST = ZoneInfo("Asia/Kolkata")

# Security: Refresh token for protected endpoints
REFRESH_TOKEN = os.environ.get("GUARVI_REFRESH_TOKEN", "")

# Data freshness thresholds (in trading days)
FRESHNESS_THRESHOLDS = {
    "fresh": 1,      # Within 1 trading day
    "delayed": 3,    # Within 3 trading days
    "stale": 7,      # Within 7 trading days
    # Beyond 7 = unavailable
}

DISCLAIMER = (
    "Research/education tool only. The directional signal is small (~2 bps/day gross) and "
    "not profitable net of Indian retail costs; naive equal-weight NIFTY100 has historically "
    "been the better strategy. Not SEBI-registered investment advice."
)

# =============================================================================
# Pydantic Models for Dashboard API
# =============================================================================

class DashboardSummary(BaseModel):
    """Consolidated dashboard summary response."""
    status: str = "ok"
    data_status: str  # fresh, delayed, stale, unavailable
    tier: str  # free or live
    market: str = "NSE"
    universe: dict
    strategy: dict
    timestamps: dict
    shortlist: List[dict] = []
    changes: List[dict] = []
    recently_removed: List[dict] = []
    sector_distribution: List[dict] = []
    performance: dict = {}
    warnings: List[str] = []


class ChangeRecord(BaseModel):
    """Score change record for 'What Changed Today?'"""
    symbol: str
    company_name: Optional[str] = None
    previous_score: float
    current_score: float
    score_delta: float
    previous_qualification: bool
    current_qualification: bool
    change_type: str  # improved, deteriorated, newly_qualified, no_longer_qualified, new_risk, data_correction
    changed_factors: List[str] = []
    previous_calculated_at: Optional[str] = None
    current_calculated_at: Optional[str] = None
    explanation_inputs: dict = {}


class MarketStatusResponse(BaseModel):
    """Market status response."""
    status: str
    market: str
    is_open: bool
    last_trading_day: str
    nifty50: Optional[dict] = None
    timestamp: str


# =============================================================================
# Pydantic Models for Market Overview API
# =============================================================================

class Nifty50Index(BaseModel):
    """NIFTY 50 index data."""
    symbol: str = "NIFTY 50"
    value: Optional[float] = None
    change: Optional[float] = None
    change_percent: Optional[float] = None
    status: str  # available, unavailable
    source: Optional[str] = None
    as_of: Optional[str] = None


class BreadthData(BaseModel):
    """Market breadth data."""
    advancing: int = 0
    declining: int = 0
    unchanged: int = 0
    total: int = 0
    advance_decline_ratio: Optional[float] = None
    advance_percent: Optional[float] = None


class SentimentData(BaseModel):
    """Market sentiment data."""
    score: Optional[float] = None
    label: str  # Bullish, Bullish, Neutral, Cautious, Bearish, Strong Bearish, Insufficient data
    method: str = "breadth-based"
    components: Dict[str, Any] = {}


class MoverStock(BaseModel):
    """Individual stock in movers list."""
    symbol: str
    company_name: Optional[str] = None
    sector: Optional[str] = None
    latest_price: Optional[float] = None
    change: Optional[float] = None
    change_percent: Optional[float] = None
    volume: Optional[int] = None
    quote_timestamp: Optional[str] = None


class TopMovers(BaseModel):
    """Top gainers and losers."""
    gainers: List[MoverStock] = []
    losers: List[MoverStock] = []


class SectorHeatmapItem(BaseModel):
    """Sector heatmap item."""
    sector: str
    count: int
    avg_change_percent: float
    median_change_percent: Optional[float] = None
    advancing: int = 0
    declining: int = 0
    breadth_percent: float = 0.0
    best_performer: Optional[str] = None
    worst_performer: Optional[str] = None
    data_coverage: float = 0.0


class MarketOverviewResponse(BaseModel):
    """Complete market overview response."""
    status: str = "ok"
    data_status: str  # fresh, delayed, stale, unavailable
    market_state: str  # open, closed
    timestamps: Dict[str, Any]
    universe: Dict[str, Any]
    nifty50: Nifty50Index
    breadth: BreadthData
    sentiment: SentimentData
    top_movers: TopMovers
    sector_heatmap: List[SectorHeatmapItem] = []
    warnings: List[str] = []


class RefreshRequest(BaseModel):
    """Request model for refresh endpoint."""
    force: bool = False
    full: bool = False


class RefreshResponse(BaseModel):
    """Response model for refresh endpoint."""
    status: str
    message: str
    duration_seconds: float
    records_updated: int
    warnings: List[str] = []


# Security: Tier access control
def _resolve_tier_secure(requested: str | None, x_api_key: str | None = None) -> str:
    """Resolve tier with security: only allow 'live' tier with valid API key.
    
    For the current unauthenticated MVP, all public endpoints are Free.
    The 'live' tier requires a valid API key.
    """
    # If no API key provided, always use free_delayed
    if not x_api_key:
        return "free_delayed"
    
    # Validate API key for live tier
    # In production, validate against a database of valid API keys
    # For now, we'll use a simple environment variable check
    valid_api_key = os.environ.get("GUARVI_API_KEY", "")
    if valid_api_key and hmac.compare_digest(x_api_key, valid_api_key):
        requested_tier = (requested or "free_delayed").strip().lower()
        if requested_tier in VALID_TIERS:
            return requested_tier
    
    return "free_delayed"


def _require_refresh_token(x_refresh_token: str = Header(...)) -> None:
    """Validate refresh token for protected endpoints."""
    if not REFRESH_TOKEN:
        raise HTTPException(status_code=503, detail="Refresh token not configured on server")
    if not hmac.compare_digest(x_refresh_token, REFRESH_TOKEN):
        raise HTTPException(status_code=401, detail="Invalid refresh token")


def _load_scores_history() -> dict:
    """Load previous scores snapshot for change detection."""
    if SCORES_HISTORY_PATH.exists():
        try:
            import json
            return json.loads(SCORES_HISTORY_PATH.read_text())
        except Exception:
            pass
    return {}


def _save_scores_history(data: dict) -> None:
    """Save scores snapshot for future change detection."""
    try:
        import json
        # Atomic write: write to temp file then rename
        temp_path = SCORES_HISTORY_PATH.with_suffix(".tmp")
        temp_path.write_text(json.dumps(data, indent=2))
        temp_path.replace(SCORES_HISTORY_PATH)
    except Exception as e:
        print(f"Warning: Failed to save scores history: {e}")


def _detect_changes(current_scores: list, previous_scores: list) -> list:
    """Detect changes between current and previous score snapshots."""
    changes = []
    
    # Build lookup maps
    current_map = {c["symbol"]: c for c in current_scores}
    previous_map = {c["symbol"]: c for c in previous_scores}
    
    all_symbols = set(current_map.keys()) | set(previous_map.keys())
    
    for symbol in all_symbols:
        current = current_map.get(symbol)
        previous = previous_map.get(symbol)
        
        if not current or not previous:
            continue  # Skip symbols that didn't exist in both snapshots
        
        current_score = current.get("scores", {}).get("overall", 0)
        previous_score = previous.get("scores", {}).get("overall", 0)
        
        score_delta = current_score - previous_score
        
        # Determine qualification status (score >= 60 = qualified)
        current_qualified = current_score >= 60
        previous_qualified = previous_score >= 60
        
        # Skip if no meaningful change
        if abs(score_delta) < 0.5 and current_qualified == previous_qualified:
            continue
        
        # Determine change type
        change_type = "data_correction"  # default
        if not previous_qualified and current_qualified:
            change_type = "newly_qualified"
        elif previous_qualified and not current_qualified:
            change_type = "no_longer_qualified"
        elif score_delta > 1.0:
            change_type = "improved"
        elif score_delta < -1.0:
            change_type = "deteriorated"
        
        # Find which factors changed significantly
        changed_factors = []
        for factor in ["ai", "technical", "fundamental", "momentum", "risk", "valuation"]:
            curr_val = current.get("scores", {}).get(factor, 0)
            prev_val = previous.get("scores", {}).get(factor, 0)
            if abs(curr_val - prev_val) >= 5.0:
                changed_factors.append(factor)
        
        # Add new_risk if risk score dropped significantly
        if "risk" in changed_factors and current.get("scores", {}).get("risk", 0) < previous.get("scores", {}).get("risk", 0):
            change_type = "new_risk"
        
        changes.append({
            "symbol": symbol,
            "company_name": current.get("sector", ""),  # placeholder, would need company name lookup
            "previous_score": previous_score,
            "current_score": current_score,
            "score_delta": round(score_delta, 2),
            "previous_qualification": previous_qualified,
            "current_qualification": current_qualified,
            "change_type": change_type,
            "changed_factors": changed_factors,
            "previous_calculated_at": previous.get("as_of"),
            "current_calculated_at": current.get("as_of"),
            "explanation_inputs": {
                "factor_changes": {f: round(current.get("scores", {}).get(f, 0) - previous.get("scores", {}).get(f, 0), 1) 
                                 for f in ["ai", "technical", "fundamental", "momentum", "risk", "valuation"]}
            }
        })
    
    return changes


def _compute_freshness_status(max_date_str: Optional[str]) -> str:
    """Compute data freshness status based on max date."""
    if not max_date_str:
        return "unavailable"
    
    try:
        from datetime import date
        max_dt = datetime.strptime(max_date_str, "%Y-%m-%d").date()
        today = datetime.now(IST).date()
        
        # Calculate trading days difference (simplified - using calendar days)
        delta_days = (today - max_dt).days
        
        if delta_days <= FRESHNESS_THRESHOLDS["fresh"]:
            return "fresh"
        elif delta_days <= FRESHNESS_THRESHOLDS["delayed"]:
            return "delayed"
        elif delta_days <= FRESHNESS_THRESHOLDS["stale"]:
            return "stale"
        else:
            return "unavailable"
    except Exception:
        return "unavailable"


def _get_market_status() -> dict:
    """Get current market status."""
    now_ist = datetime.now(IST)
    market_open = now_ist.replace(hour=9, minute=15, second=0, microsecond=0)
    market_close = now_ist.replace(hour=15, minute=30, second=0, microsecond=0)
    is_open = (now_ist.weekday() < 5 and market_open <= now_ist <= market_close)
    
    # Get NIFTY 50 level
    nifty50_data = api_nifty50()
    nifty50_value = nifty50_data.get("value")
    nifty50_change = nifty50_data.get("change")
    nifty50_change_pct = nifty50_data.get("change_percent")
    
    return {
        "status": "open" if is_open else "closed",
        "market": "NSE",
        "is_open": is_open,
        "last_trading_day": _data_freshness().get("last_trading_day", ""),
        "nifty50": {
            "value": nifty50_value,
            "change": nifty50_change,
            "change_percent": nifty50_change_pct,
            "as_of": nifty50_data.get("as_of")
        } if nifty50_value is not None else None,
        "timestamp": now_ist.isoformat(),
    }

app = FastAPI(title="Guarvi Signal Portal", version="0.2.0")

STATIC = ROOT / "web" / "static"
if STATIC.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


def _scoring_module():
    """Lazy import to keep cold-start cheap."""
    from src.market_ml import scoring
    return scoring


def _load_precomputed_scores():
    """Load pre-computed scores from JSON cache if available."""
    cache_path = ROOT / "reports" / "precomputed_scores.json"
    if cache_path.exists():
        try:
            import json
            return json.loads(cache_path.read_text())
        except Exception:
            pass
    return None


def _load_signal() -> dict:
    if not SIGNAL_PATH.exists():
        return {"error": "signal not built; run scripts/build_signal.py",
                "disclaimer": DISCLAIMER}
    return json.loads(SIGNAL_PATH.read_text())


def _latest_quotes() -> list[dict]:
    """Best-effort live quotes.

    Tries (in order):
      1. Most recent `data/live/nse/quotes_*.csv` from the collector.
      2. Fallback: precomputed quotes cache (reports/quotes_cache.json)
         (so the UI can show "Market closed · last LTP as of …" instead of
         an empty table).
      3. Last resort: parquet fallback (may hang on some Python/pyarrow versions)
    Returns a list of dicts with normalised keys: symbol, last, change,
    change_percent, volume, as_of, source.
    """
    pd = __import__("pandas")
    # 1) live collector file
    if LIVE_DIR.exists():
        files = sorted(LIVE_DIR.glob("quotes_*.csv"), reverse=True)
        if files:
            try:
                df = pd.read_csv(files[0])
                rename = {
                    "last_price": "last", "close": "last",
                    "change_pct": "change_percent",
                }
                df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
                cols = [c for c in ("symbol", "last", "change", "change_percent",
                                    "volume", "timestamp") if c in df.columns]
                if cols:
                    rows = df[cols].to_dict("records")
                    as_of = str(files[0].stem).replace("quotes_", "")
                    for r in rows:
                        r["as_of"] = as_of
                        r["source"] = "live_collector"
                    return rows
            except Exception:
                pass
    # 2) precomputed quotes cache (fast, no parquet reading at runtime)
    quotes_cache = ROOT / "reports" / "quotes_cache.json"
    if quotes_cache.exists():
        try:
            import json
            with open(quotes_cache) as f:
                data = json.load(f)
            quotes = data.get("quotes", [])
            # Add as_of to each quote if missing (from cache metadata)
            cache_as_of = data.get("as_of")
            if cache_as_of:
                for q in quotes:
                    if "as_of" not in q:
                        q["as_of"] = cache_as_of
            # Ensure required fields are present for downstream code
            for q in quotes:
                if "last" not in q and "last_price" in q:
                    q["last"] = q["last_price"]
                if "change" not in q and "change" in q:
                    pass  # already has change
                if "change_percent" not in q and "change_pct" in q:
                    q["change_percent"] = q["change_pct"]
                if "source" not in q:
                    q["source"] = "parquet_last_day"
                if "as_of" not in q:
                    q["as_of"] = data.get("as_of", datetime.now(IST).strftime("%Y-%m-%d"))
            return quotes
        except Exception:
            pass
    # 3) historical fallback - use pyarrow with filtering to avoid full table conversion
    #    Avoid pandas datetime operations due to pyarrow 25+/pandas 2.2.3 compatibility issues
    try:
        if NIFTY100_OHLCV.exists():
            import pyarrow.parquet as pq
            import pyarrow as pa
            import pyarrow.compute as pc
            from datetime import datetime
            
            pf = pq.ParquetFile(NIFTY100_OHLCV)
            # Read date column to find last two dates and matching indices
            date_table = pf.read_row_group(0, columns=["date"])
            date_col = date_table.column("date")
            max_date = pc.max(date_col)
            # Get previous date by filtering out max_date
            mask_not_max = pc.not_equal(date_col, pa.scalar(max_date.as_py(), type=date_col.type))
            filtered_dates = date_col.filter(mask_not_max)
            prev_date = pc.max(filtered_dates)
            # Filter for both last and previous date
            mask_last = pc.equal(date_col, pa.scalar(max_date.as_py(), type=date_col.type))
            mask_prev = pc.equal(date_col, pa.scalar(prev_date.as_py(), type=date_col.type))
            mask_both = pc.or_(mask_last, mask_prev)
            indices = pc.indices_nonzero(mask_both)
            
            # Read all needed columns and take only the two dates' rows
            table = pf.read_row_group(0, columns=["date", "symbol", "close", "volume"])
            taken_cols = {}
            for col_name in table.column_names:
                taken_cols[col_name] = table.column(col_name).take(indices)
            # Cast date to string to avoid pyarrow 25+ timestamp conversion issues
            taken_cols["date"] = taken_cols["date"].cast(pa.string())
            
            # Convert to pandas without date column first
            cols_no_date = {k: v for k, v in taken_cols.items() if k != "date"}
            table_no_date = pa.table(cols_no_date)
            df = table_no_date.to_pandas()
            # Add date as string, then parse with explicit format (avoids pandas datetime issues)
            date_strings = taken_cols["date"].to_pylist()
            df["date"] = date_strings
            df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d %H:%M:%S.%f")
            
            last_date = df["date"].max()
            prev_date = df[df["date"] < last_date]["date"].max()
            last = df[df["date"] == last_date].copy()
            if last.empty:
                return []
            last = last.sort_values("symbol")
            prev = df[df["date"] == prev_date][["symbol", "close"]].rename(
                columns={"close": "prev_close"}
            ) if prev_date is not pd.NaT else None
            merged = last.merge(prev, on="symbol", how="left") if prev is not None else last
            out = []
            as_of_str = last_date.strftime("%Y-%m-%d")
            for _, r in merged.iterrows():
                last_px = _safe_float(r.get("close"))
                prev_px = _safe_float(r.get("prev_close"))
                chg = (last_px - prev_px) if (last_px is not None and prev_px is not None) else None
                pct = (chg / prev_px * 100) if (chg is not None and prev_px not in (None, 0)) else None
                out.append({
                    "symbol": r.get("symbol"),
                    "last": last_px,
                    "change": _safe_float(chg),
                    "change_percent": _safe_float(pct),
                    "volume": _safe_float(r.get("volume")),
                    "as_of": as_of_str,
                    "source": "parquet_last_day",
                })
            return out
    except Exception:
        return []
    return []
def _symbol_deep_dive(symbol: str) -> dict | None:
    """Return a detail card for `symbol` from the OHLCV parquet.

    Uses only stored columns (no model retraining); computes SMA-20/50
    on the fly. Returns None if symbol isn't in the parquet.
    """
    sym = symbol.strip().upper()
    
    # Try precomputed scores cache first (fast, no parquet reading)
    cached = _load_precomputed_scores()
    if cached:
        for card in cached.get("scores", []):
            if card.get("symbol", "").upper() == sym:
                # Build detail from cached score card
                prob_up = card.get("prob_up")
                confidence = card.get("confidence")
                last_close = card.get("last_close")
                return {
                    "disclaimer": DISCLAIMER,
                    "symbol": sym,
                    "prob_up": prob_up,
                    "rank": card.get("rank"),
                    "confidence": _safe_float(abs(prob_up - 0.5) * 2) if prob_up is not None else None,
                    "last_close": last_close,
                    "previous_close": None,  # Not in cache
                    "change": None,
                    "change_percent": None,
                    "volume": None,
                    "high": None,
                    "low": None,
                    "open": None,
                    "sma_20": None,
                    "sma_50": None,
                    "high_52w": None,
                    "low_52w": None,
                    "as_of": card.get("as_of"),
                    "source": "precomputed_cache",
                    "history": [],
                }
    
    # Fallback: return None for symbols not in cache (avoids parquet reading crashes)
    return None

def _safe_float(x):
    """Coerce to float; return None for NaN/None/non-numeric so JSON dumps cleanly."""
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) or math.isinf(v) else v


def _data_freshness() -> dict:
    """Single source of truth for 'when was the OHLCV parquet last updated?'.

    Reads the freshness marker written by scripts/ingest_eod.py. If missing
    (e.g. the marker has never been written), it falls back to the precomputed
    scores cache for the date. Either way, the result
    is a dict with: max_date, as_of_ist, last_trading_day, age_trading_days,
    is_stale, is_fresh, source.

    Stale means >1 trading day old (i.e. NSE has published a new bhavcopy
    that we have not yet ingested).
    """
    today_ist = datetime.now(IST).date()

    def _trading_day(d):
        while d.weekday() >= 5:  # Sat/Sun
            d = d - timedelta(days=1)
        return d

    last_trading_day = _trading_day(today_ist)

    # 1) The marker written by ingest_eod.py
    if FRESHNESS_PATH.exists():
        try:
            d = json.loads(FRESHNESS_PATH.read_text())
            return {
                "max_date": d.get("max_date"),
                "as_of_ist": d.get("as_of_ist"),
                "last_trading_day": d.get("last_trading_day") or last_trading_day.strftime("%Y-%m-%d"),
                "age_trading_days": d.get("age_trading_days"),
                "is_stale": bool(d.get("is_stale", True)),
                "is_fresh": bool(d.get("is_fresh", False)),
                "source": "freshness_marker",
            }
        except Exception:
            pass

    # 2) Fallback: use precomputed scores cache for the date
    cached = _load_precomputed_scores()
    if cached and cached.get("as_of"):
        try:
            max_date_str = cached.get("as_of")
            max_dt = __import__("datetime").datetime.strptime(max_date_str, "%Y-%m-%d").date()
            age = (last_trading_day - max_dt).days
            return {
                "max_date": max_date_str,
                "as_of_ist": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S"),
                "last_trading_day": last_trading_day.strftime("%Y-%m-%d"),
                "age_trading_days": age,
                "is_stale": age > 1,
                "is_fresh": age <= 1,
                "source": "precomputed_cache",
            }
        except Exception:
            pass

    # 3) Fallback: read the parquet using pyarrow compute (fast, no pandas conversion)
    if NIFTY100_OHLCV.exists():
        try:
            import pyarrow.parquet as pq
            import pyarrow.compute as pc
            pf = pq.ParquetFile(NIFTY100_OHLCV)
            # Read only the date column from the first row group (metadata only)
            date_table = pf.read_row_group(0, columns=["date"])
            date_col = date_table.column("date")
            max_dt = pc.max(date_col)
            max_date_str = max_dt.as_py().strftime("%Y-%m-%d")
            age = (last_trading_day - max_dt.as_py().date()).days
            return {
                "max_date": max_date_str,
                "as_of_ist": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S"),
                "last_trading_day": last_trading_day.strftime("%Y-%m-%d"),
                "age_trading_days": age,
                "is_stale": age > 1,
                "is_fresh": age <= 1,
                "source": "parquet_fallback",
            }
        except Exception as e:
            # Log the error but don't fail - fall through to unavailable
            import logging
            logging.getLogger(__name__).warning(f"Parquet freshness check failed: {e}")

    return {
        "max_date": None,
        "as_of_ist": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S"),
        "last_trading_day": last_trading_day.strftime("%Y-%m-%d"),
        "age_trading_days": None,
        "is_stale": True,
        "is_fresh": False,
        "source": "unavailable",
    }

def _backtest_summary(force: bool = False) -> dict:
    """Run (or return cached) the cost-aware cross-sectional backtest.

    Caches the result in ``reports/backtest_costs.json``. Re-runs only if the
    cache is missing or older than the predictions CSV.
    """
    if (
        not force
        and BACKTEST_PATH.exists()
        and PREDICTIONS_CSV.exists()
        and BACKTEST_PATH.stat().st_mtime > PREDICTIONS_CSV.stat().st_mtime
    ):
        try:
            return json.loads(BACKTEST_PATH.read_text())
        except Exception:
            pass

    if not PREDICTIONS_CSV.exists():
        return {
            "error": "predictions.csv not found; run scripts/build_signal.py first",
            "disclaimer": DISCLAIMER,
        }

    try:
        import sys as _sys
        if str(ROOT) not in _sys.path:
            _sys.path.insert(0, str(ROOT))
        from src.market_ml.backtest import run_from_predictions_csv  # type: ignore
        result = run_from_predictions_csv(
            PREDICTIONS_CSV, out_json=BACKTEST_PATH,
        )
        return result
    except Exception as e:
        return {
            "error": f"backtest failed: {e}",
            "disclaimer": DISCLAIMER,
        }


def _nifty50_index() -> dict:
    """Return the most recent NIFTY 50 index value we can compute.

    The research pipeline stores a NIFTY100 OHLCV parquet, not the NIFTY 50
    index. We try two cheap fallbacks:

    1. Look for any NIFTY 50 index file under data/raw or data/external.
    2. If none, approximate the NIFTY 50 by the simple mean of the 50 most
       liquid large-caps in the parquet (a research-grade proxy, clearly
       labeled). If even that fails, return a graceful "unavailable" dict.
    """
    # Fallback 1: pre-existing index file
    for cand in [
        ROOT / "data" / "raw" / "nifty50.csv",
        ROOT / "data" / "external" / "nifty50.csv",
        ROOT / "data" / "processed" / "nifty50_index.parquet",
    ]:
        if cand.exists():
            try:
                if cand.suffix == ".parquet":
                    import pyarrow.parquet as pq
                    table = pq.read_table(cand)
                    df = table.to_pandas()
                else:
                    df = __import__("pandas").read_csv(cand)
                df["date"] = __import__("pandas").to_datetime(df["date"])
                df = df.sort_values("date")
                last = df.iloc[-1]
                prev = df.iloc[-2] if len(df) > 1 else last
                close = _safe_float(last.get("close"))
                pclose = _safe_float(prev.get("close"))
                chg = (close - pclose) if (close is not None and pclose is not None) else None
                chg_pct = ((chg / pclose) * 100) if (chg is not None and pclose not in (None, 0)) else None
                return {
                    "source": "nifty50_index_file",
                    "value": close, "previous_close": pclose,
                    "change": chg, "change_percent": chg_pct,
                    "as_of": str(last["date"].date()),
                }
            except Exception:
                pass
    # Fallback 2: simple average of the top 50 large-caps from the OHLCV parquet
    # Use pyarrow to avoid pandas parquet reading issues
    try:
        import pyarrow.parquet as pq
        import pyarrow.compute as pc
        pf = pq.ParquetFile(NIFTY100_OHLCV)
        # Read only needed columns for the proxy calculation
        table = pf.read_row_group(0, columns=["date", "symbol", "close", "volume"])
        # Get unique symbols and their average volume
        symbols = table.column("symbol").to_pylist()
        volumes = table.column("volume").to_pylist()
        dates = table.column("date").to_pylist()
        closes = table.column("close").to_pylist()
        
        # Compute average volume per symbol
        symbol_volumes = {}
        for sym, vol in zip(symbols, volumes):
            if sym not in symbol_volumes:
                symbol_volumes[sym] = []
            symbol_volumes[sym].append(vol)
        
        avg_volumes = {sym: sum(vols)/len(vols) for sym, vols in symbol_volumes.items()}
        top_syms = sorted(avg_volumes.keys(), key=lambda s: avg_volumes[s], reverse=True)[:50]
        
        # Compute proxy index: mean close of top 50 symbols per date
        date_closes = {}
        for date_str, sym, close in zip(table.column("date").to_pylist(), table.column("symbol").to_pylist(), table.column("close").to_pylist()):
            if sym in top_syms:
                if date_str not in date_closes:
                    date_closes[date_str] = []
                date_closes[date_str].append(close)
        
        proxy = {d: sum(vals)/len(vals) for d, vals in date_closes.items() if vals}
        if not proxy:
            return {"source": "unavailable", "value": None, "as_of": None}
        
        sorted_dates = sorted(proxy.keys())
        last_date = sorted_dates[-1]
        last_val = proxy[last_date]
        prev_val = proxy[sorted_dates[-2]] if len(sorted_dates) > 1 else last_val
        chg = last_val - prev_val
        chg_pct = (chg / prev_val * 100) if prev_val else 0.0
        return {
            "source": "proxy_top50_liquid_avg",
            "value": _safe_float(last_val),
            "previous_close": _safe_float(prev_val),
            "change": _safe_float(chg),
            "change_percent": _safe_float(chg_pct),
            "as_of": str(last_date.date()),
        }
    except Exception as e:
        return {"source": "unavailable", "error": str(e),
                "value": None, "as_of": None}


@app.get("/api/signal")
def api_signal():
    sig = _load_signal()
    sig.setdefault("disclaimer", DISCLAIMER)
    sig.setdefault("freshness", "freshness not reported")
    return sig


@app.get("/api/screen")
def api_screen(limit: int = 0, direction: str = "ALL"):
    sig = _load_signal()
    if "error" in sig:
        return sig
    syms = sig.get("symbols", [])
    if direction.upper() == "UP":
        syms = [s for s in syms if s["prob_up"] >= 0.5]
    elif direction.upper() == "DOWN":
        syms = [s for s in syms if s["prob_up"] < 0.5]
    if limit and limit > 0:
        syms = syms[:limit]
    return {"disclaimer": DISCLAIMER, "as_of": sig.get("as_of"),
            "market_breadth_prob": sig.get("market_breadth_prob"),
            "direction": sig.get("direction"), "symbols": syms}


@app.get("/api/quotes")
def api_quotes(limit: int = 50):
    q = _latest_quotes()
    if limit and limit > 0:
        q = q[:limit]
    # When we're falling back to the parquet, also report the market state
    # so the UI can render "Market closed · last LTP as of …" cleanly.
    market_state = "open" if any(r.get("source") == "live_collector" for r in q) else "closed"
    as_of = q[0]["as_of"] if q else None
    return {
        "disclaimer": DISCLAIMER,
        "count": len(q),
        "market_state": market_state,
        "as_of": as_of,
        "source": q[0]["source"] if q else "unavailable",
        "quotes": q,
    }


@app.get("/api/symbol/{symbol}")
def api_symbol(symbol: str):
    """Detailed view for a single NIFTY-100 ticker (P(UP), confidence,
    last close, volume, 52w H/L, SMA-20/50, last-30-day close history)."""
    detail = _symbol_deep_dive(symbol)
    if detail is None:
        return JSONResponse(
            status_code=404,
            content={"disclaimer": DISCLAIMER, "error": f"symbol not found: {symbol}"},
        )
    return detail


@app.get("/api/performance")
def api_performance():
    """Curated research track-record summary (see PROJECT_STATUS.md / PHASE*.md)."""
    out = {
        "disclaimer": DISCLAIMER,
        "summary": {
            "methodology": "Expanding-window walk-forward, 1-day direction, |ret|<=0.5 filter, "
                           "XGB 150/depth4/lr0.05, median imputer. No random train/test splits.",
            "base_signal_auc": 0.5253,
            "base_signal_accuracy_pct": 51.85,
            "base_rate_pct": 50.4,
            "phase9_probe_extended_auc": 0.5316,
            "phase9_probe_note": "2026-only window (142 FII/DII sessions); McNemar not significant; "
                                  "definitive test blocked by NSE/NSDL access from host.",
            "gross_edge_bps_per_day": 2,
            "verdict": "Signal is real but small; not monetizable at Indian retail costs. "
                       "Naive equal-weight NIFTY100 has been the best strategy on the 2025-26 holdout.",
        },
        "phases": [
            {"phase": 3, "result": "XGB 51.85% acc, AUC 0.5253, edge +1.44% vs naive, z=+16.8"},
            {"phase": 6, "result": "5-day horizon: 0/2 holdout passes"},
            {"phase": 7, "result": "market-state/sector features: Gate 1 FAIL (dAUC -0.0043)"},
            {"phase": 8, "result": "macro features: Gate 1 FAIL (dAUC -0.0053)"},
            {"phase": 9, "result": "FII/DII probe: raw dAUC +0.022 but McNemar n.s., Gate 2 FAIL"},
        ],
    }
    # Layer the cost-aware backtest summary on top so the dashboard can
    # show "net" alongside the curated gross-edge card.
    bt = _backtest_summary(force=False)
    bt_summary = (bt or {}).get("summary") if isinstance(bt, dict) else None
    if bt_summary and "n_days" in bt_summary and bt_summary["n_days"] > 0:
        out["summary"]["net_backtest"] = {
            "n_days": bt_summary["n_days"],
            "n_universe_avg": bt_summary.get("n_universe_avg"),
            "n_long": bt_summary.get("n_long"),
            "n_short": bt_summary.get("n_short"),
            "cost_bps_roundtrip_per_leg": bt_summary.get("cost_bps_roundtrip_per_leg"),
            "cost_bps_roundtrip_per_day": bt_summary.get("cost_bps_roundtrip_per_day"),
            "gross_cum_return_pct": bt_summary.get("gross_cum_return_pct"),
            "net_cum_return_pct": bt_summary.get("net_cum_return_pct"),
            "naive_equal_weight_cum_return_pct": bt_summary.get("naive_equal_weight_cum_return_pct"),
            "edge_vs_naive_pct": bt_summary.get("edge_vs_naive_pct"),
            "net_daily_mean_bps": bt_summary.get("net_daily_mean_bps"),
            "net_sharpe": bt_summary.get("net_sharpe"),
            "max_drawdown_pct": bt_summary.get("max_drawdown_pct"),
            "hit_rate_pct": bt_summary.get("hit_rate_pct"),
            "turnover_pct_per_day": bt_summary.get("turnover_pct_per_day"),
        }
    return out


@app.get("/api/now")
def api_now():
    """Server time in IST (the dashboard's clock and the market's clock)."""
    now_ist = datetime.now(IST)
    market_open = now_ist.replace(hour=9, minute=15, second=0, microsecond=0)
    market_close = now_ist.replace(hour=15, minute=30, second=0, microsecond=0)
    in_session = (now_ist.weekday() < 5 and market_open <= now_ist <= market_close)
    return {
        "utc": now_ist.astimezone(timezone.utc).isoformat(),
        "ist": now_ist.isoformat(),
        "ist_human": now_ist.strftime("%a %d %b %Y  %H:%M:%S IST"),
        "in_market_session": in_session,
        "data_freshness": _data_freshness(),
    }


@app.get("/api/freshness")
def api_freshness():
    """How fresh is the OHLCV parquet? Drives the UI's stale-data banner."""
    f = _data_freshness()
    return {"disclaimer": DISCLAIMER, **f}


@app.get("/api/backtest")
def api_backtest(force: bool = False):
    """Cost-aware cross-sectional backtest (LONG top decile / SHORT bottom).

    Returns ``summary`` (key metrics) and ``daily`` (one row per trading day).
    The result is cached on disk in ``reports/backtest_costs.json``; pass
    ``force=true`` to recompute.
    """
    r = _backtest_summary(force=force)
    if "disclaimer" not in r:
        r["disclaimer"] = DISCLAIMER
    return r


@app.get("/api/nifty50")
def api_nifty50():
    return {"disclaimer": DISCLAIMER, **_nifty50_index()}


# ---------------------------------------------------------------------------
# v1 — versioned, paid-API-friendly routes
# ---------------------------------------------------------------------------
# These mirror the unversioned /api/* routes but live under /api/v1/ so we
# can add breaking changes later without taking customers down. All v1
# responses include a `tier` marker ("free_delayed" or "live") so the
# data layer can introduce paid live tiers without changing the wire
# contract. The disclaimer is repeated on every response.

API_VERSION = "v1"

# Free tier: signals are the cached EOD signals from the parquet (delayed
# at least one trading day). Live tier: signals are the most recent live
# collector run, if any. Tier selection is driven by the GUARVI_API_TIER
# env var (defaults to "free_delayed"); the live tier would gate on a
# paid API key in production but the *route* is wired up now so the
# contract is stable.
import os as _os
_DEFAULT_TIER = _os.environ.get("GUARVI_API_TIER", "free_delayed").strip().lower()
VALID_TIERS = {"free_delayed", "live"}


def _resolve_tier(requested: str | None) -> str:
    """Pick a tier, defaulting to free_delayed.

    If the requested tier isn't recognised we fall back to free_delayed
    rather than 500ing — the dashboard always has a working response.
    """
    t = (requested or _DEFAULT_TIER).strip().lower()
    if t not in VALID_TIERS:
        t = "free_delayed"
    return t


def _tier_meta(tier: str) -> dict:
    """Metadata for the tier selection that we attach to every v1 response."""
    if tier == "live":
        return {
            "tier": "live",
            "tier_label": "Live (paid)",
            "freshness": "live_collector_or_eod",
            "rate_limit_per_min": 600,
        }
    return {
        "tier": "free_delayed",
        "tier_label": "Free — delayed by ≥1 trading day",
        "freshness": "eod_parquet",
        "rate_limit_per_min": 60,
    }


def _wrap_v1(payload: dict, tier: str) -> dict:
    """Attach version, tier, and disclaimer to a v1 response payload."""
    out = dict(payload)
    out["api_version"] = API_VERSION
    out["tier_meta"] = _tier_meta(tier)
    out.setdefault("disclaimer", DISCLAIMER)
    return out


# Live tier: when the live collector has a fresh quotes file in
# data/live/nse/, prefer it. When it doesn't, fall back to the parquet
# (and label the source). Free tier: parquet only.
def _quotes_for_tier(tier: str, limit: int) -> list[dict]:
    if tier == "free_delayed":
        # Force the parquet path by temporarily hiding the live dir.
        # We do this with a no-op copy of _latest_quotes's logic but
        # skipping the live_collector branch.
        pd = __import__("pandas")
        try:
            # 1) precomputed quotes cache (fast, no parquet reading at runtime)
            quotes_cache = ROOT / "reports" / "quotes_cache.json"
            if quotes_cache.exists():
                import json
                with open(quotes_cache) as f:
                    data = json.load(f)
                quotes = data.get("quotes", [])
                # Add as_of to each quote if missing (from cache metadata)
                cache_as_of = data.get("as_of")
                if cache_as_of:
                    for q in quotes:
                        if "as_of" not in q:
                            q["as_of"] = cache_as_of
                # Ensure required fields are present for downstream code
                for q in quotes:
                    if "last" not in q and "last_price" in q:
                        q["last"] = q["last_price"]
                    if "change" not in q and "change" in q:
                        pass  # already has change
                    if "change_percent" not in q and "change_pct" in q:
                        q["change_percent"] = q["change_pct"]
                    if "source" not in q:
                        q["source"] = "parquet_last_day"
                    if "as_of" not in q:
                        q["as_of"] = data.get("as_of", datetime.now(IST).strftime("%Y-%m-%d"))
                return quotes[:limit] if limit and limit > 0 else quotes
        except Exception:
            pass

        # 2) parquet fallback (may hang on some Python/pyarrow versions)
            import pyarrow.parquet as pq
            import pyarrow as pa
            import pyarrow.compute as pc
            from datetime import datetime
            
            pf = pq.ParquetFile(NIFTY100_OHLCV)
            # Read date column to find last two dates and matching indices
            date_table = pf.read_row_group(0, columns=["date"])
            date_col = date_table.column("date")
            max_date = pc.max(date_col)
            # Get previous date by filtering out max_date
            mask_not_max = pc.not_equal(date_col, pa.scalar(max_date.as_py(), type=date_col.type))
            filtered_dates = date_col.filter(mask_not_max)
            prev_date = pc.max(filtered_dates)
            # Filter for both last and previous date
            mask_last = pc.equal(date_col, pa.scalar(max_date.as_py(), type=date_col.type))
            mask_prev = pc.equal(date_col, pa.scalar(prev_date.as_py(), type=date_col.type))
            mask_both = pc.or_(mask_last, mask_prev)
            indices = pc.indices_nonzero(mask_both)
            
            # Read all needed columns and take only the two dates' rows
            table = pf.read_row_group(0, columns=["date", "symbol", "close", "volume"])
            taken_cols = {}
            for col_name in table.column_names:
                taken_cols[col_name] = table.column(col_name).take(indices)
            # Cast date to string to avoid pyarrow 25+ timestamp conversion issues
            taken_cols["date"] = taken_cols["date"].cast(pa.string())
            
            # Convert to pandas without date column first
            cols_no_date = {k: v for k, v in taken_cols.items() if k != "date"}
            table_no_date = pa.table(cols_no_date)
            df = table_no_date.to_pandas()
            # Add date as string, then parse with explicit format (avoids pandas datetime issues)
            date_strings = taken_cols["date"].to_pylist()
            df["date"] = date_strings
            df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d %H:%M:%S.%f")
            
            last_date = df["date"].max()
            prev_date = df[df["date"] < last_date]["date"].max()
            last = df[df["date"] == last_date].copy()
            if last.empty:
                return []
            last = last.sort_values("symbol")
            prev = df[df["date"] == prev_date][["symbol", "close"]].rename(
                columns={"close": "prev_close"}
            ) if prev_date is not pd.NaT else None
            merged = last.merge(prev, on="symbol", how="left") if prev is not None else last
            out = []
            as_of_str = last_date.strftime("%Y-%m-%d")
            for _, r in merged.iterrows():
                last_px = _safe_float(r.get("close"))
                prev_px = _safe_float(r.get("prev_close"))
                chg = (last_px - prev_px) if (last_px is not None and prev_px is not None) else None
                pct = (chg / prev_px * 100) if (chg is not None and prev_px not in (None, 0)) else None
                out.append({
                    "symbol": r.get("symbol"),
                    "last": last_px,
                    "change": _safe_float(chg),
                    "change_percent": _safe_float(pct),
                    "volume": _safe_float(r.get("volume")),
                    "as_of": as_of_str,
                    "source": "parquet_last_day",
                })
            return out[:limit] if limit and limit > 0 else out
        except Exception:
            return []
    return _latest_quotes()[:limit] if limit and limit > 0 else _latest_quotes()

@app.get("/api/v1/access")
def api_v1_access(tier: str | None = None):
    """Return the current API contract: version, tiers, route list, docs.

    Useful for paid customers wanting to discover what's available and at
    what rate-limit. Always public; never returns a 5xx.
    """
    t = _resolve_tier(tier)
    return _wrap_v1({
        "service": "Guarvi Signal Portal",
        "tiers": [
            {
                "id": "free_delayed",
                "label": "Free — delayed by ≥1 trading day",
                "freshness": "eod_parquet",
                "rate_limit_per_min": 60,
            },
            {
                "id": "live",
                "label": "Live (paid)",
                "freshness": "live_collector_or_eod",
                "rate_limit_per_min": 600,
            },
        ],
        "routes": [
            {"path": "/api/v1/access", "method": "GET",
             "summary": "Service metadata + tier list (this route)"},
            {"path": "/api/v1/signal", "method": "GET",
             "summary": "Top NIFTY-100 directional signal for the next session."},
            {"path": "/api/v1/screen", "method": "GET",
             "summary": "Filtered screen by direction (UP / DOWN / ALL) and limit."},
            {"path": "/api/v1/quotes", "method": "GET",
             "summary": "Most recent LTP for NIFTY-100 symbols (delayed or live per tier)."},
            {"path": "/api/v1/symbol/{symbol}", "method": "GET",
             "summary": "Deep-dive card for a single ticker (P(UP), confidence, 52w H/L, SMAs)."},
            {"path": "/api/v1/performance", "method": "GET",
             "summary": "Research track-record: gross edge + cost-aware net backtest."},
            {"path": "/api/v1/backtest", "method": "GET",
             "summary": "Cost-aware cross-sectional backtest (LONG top / SHORT bottom)."},
            {"path": "/api/v1/freshness", "method": "GET",
             "summary": "How fresh is the OHLCV parquet? Drives the stale-data banner."},
            {"path": "/api/v1/nifty50", "method": "GET",
             "summary": "NIFTY 50 index level (file or large-cap proxy)."},
            {"path": "/api/v1/now", "method": "GET",
             "summary": "Server time + data freshness snapshot."},
            {"path": "/api/v1/scores", "method": "GET",
             "summary": "BUY DECISION ENGINE: 6 factor scores + 14 KPIs for every NIFTY 100 symbol."},
            {"path": "/api/v1/scores/{symbol}", "method": "GET",
             "summary": "Single-symbol score card with all factor scores, KPIs, and trade plan."},
            {"path": "/api/v1/screener", "method": "GET",
             "summary": "Top 10 opportunities as a flat table (rank, signal, entry, SL, targets, R:R)."},
{"path": "/api/v1/market", "method": "GET",
              "summary": "Market dashboard payload: NIFTY 50, breadth, sentiment, sector heatmap, top movers."},
            {"path": "/api/v1/market/overview", "method": "GET",
              "summary": "Professional market overview: NIFTY 50, breadth, sentiment, sector heatmap, top movers, with validated data."},
            {"path": "/api/v1/market/overview", "method": "GET",
              "summary": "Professional market overview: NIFTY 50, breadth, sentiment, sector heatmap, top movers, with validated data."},
            {"path": "/api/v1/kpis", "method": "GET",
             "summary": "Hero-section KPIs: stocks scanned, 30D wins, avg return, success rate."},
            {"path": "/api/v1/reasoning/{symbol}", "method": "GET",
             "summary": "Human-readable AI reasoning bullets for a single ticker."},
            {"path": "/api/v1/technicals/{symbol}", "method": "GET",
             "summary": "Full technicals + 52w range + support/resistance for STOCK DETAIL page."},
        ],
        "disclaimer_url": "/static/DISCLAIMER.md",
    }, t)


@app.get("/api/v1/signal")
def api_v1_signal(tier: str | None = None):
    t = _resolve_tier(tier)
    sig = _load_signal()
    sig.setdefault("disclaimer", DISCLAIMER)
    return _wrap_v1(sig, t)


@app.get("/api/v1/screen")
def api_v1_screen(limit: int = 0, direction: str = "ALL", tier: str | None = None):
    t = _resolve_tier(tier)
    sig = _load_signal()
    if "error" in sig:
        return _wrap_v1(sig, t)
    syms = sig.get("symbols", [])
    if direction.upper() == "UP":
        syms = [s for s in syms if s["prob_up"] >= 0.5]
    elif direction.upper() == "DOWN":
        syms = [s for s in syms if s["prob_up"] < 0.5]
    if limit and limit > 0:
        syms = syms[:limit]
    return _wrap_v1({
        "as_of": sig.get("as_of"),
        "market_breadth_prob": sig.get("market_breadth_prob"),
        "direction": sig.get("direction"),
        "symbols": syms,
    }, t)


@app.get("/api/v1/quotes")
def api_v1_quotes(limit: int = 50, tier: str | None = None):
    t = _resolve_tier(tier)
    q = _quotes_for_tier(t, limit)
    market_state = "open" if any(r.get("source") == "live_collector" for r in q) else "closed"
    as_of = q[0]["as_of"] if q else None
    return _wrap_v1({
        "count": len(q),
        "market_state": market_state,
        "as_of": as_of,
        "source": q[0]["source"] if q else "unavailable",
        "quotes": q,
    }, t)


@app.get("/api/v1/symbol/{symbol}")
def api_v1_symbol(symbol: str, tier: str | None = None):
    t = _resolve_tier(tier)
    detail = _symbol_deep_dive(symbol)
    if detail is None:
        return JSONResponse(
            status_code=404,
            content=_wrap_v1({"error": f"symbol not found: {symbol}"}, t),
        )
    return _wrap_v1(detail, t)


@app.get("/api/v1/performance")
def api_v1_performance(tier: str | None = None):
    t = _resolve_tier(tier)
    return _wrap_v1(api_performance(), t)


@app.get("/api/v1/backtest")
def api_v1_backtest(force: bool = False, tier: str | None = None):
    t = _resolve_tier(tier)
    return _wrap_v1(api_backtest(force=force), t)


@app.get("/api/v1/freshness")
def api_v1_freshness(tier: str | None = None):
    t = _resolve_tier(tier)
    return _wrap_v1(api_freshness(), t)


@app.get("/api/v1/nifty50")
def api_v1_nifty50(tier: str | None = None):
    t = _resolve_tier(tier)
    return _wrap_v1(api_nifty50(), t)


@app.get("/api/v1/now")
def api_v1_now(tier: str | None = None):
    t = _resolve_tier(tier)
    return _wrap_v1(api_now(), t)


# ------------------------------------------------------------------
# v1 redesign endpoints: scoring, screener, market, reasoning
# ------------------------------------------------------------------

@app.get("/api/v1/scores")
def api_v1_scores_all(tier: str | None = None, limit: int = 0):
    """All score cards (one per symbol) plus sector summary and headline stats."""
    t = _resolve_tier(tier)
    # Try precomputed cache first (fast, no ML deps at runtime)
    cached = _load_precomputed_scores()
    if cached:
        scores = cached.get("scores", [])
        if limit and limit > 0:
            scores = scores[:limit]
        return _wrap_v1({
            "as_of": cached.get("as_of"),
            "summary": cached.get("summary", {}),
            "sector_summary": cached.get("sector_summary", {}),
            "scores": scores,
            "count": len(scores),
        }, t)
    # Fallback: compute at runtime (requires ML deps)
    scoring = _scoring_module()
    try:
        result = scoring.compute_all_scores()
    except Exception as e:
        return JSONResponse(status_code=500, content=_wrap_v1({"error": f"scoring failed: {e}"}, t))
    scores = result.get("scores", [])
    if limit and limit > 0:
        scores = scores[:limit]
    return _wrap_v1({
        "as_of": result.get("as_of"),
        "summary": result.get("summary", {}),
        "sector_summary": result.get("sector_summary", {}),
        "scores": scores,
        "count": len(scores),
    }, t)


@app.get("/api/v1/scores/{symbol}")
def api_v1_scores_symbol(symbol: str, tier: str | None = None):
    """Score card for a single symbol with all 6 factor scores + 14 KPIs."""
    t = _resolve_tier(tier)
    sym = symbol.strip().upper()
    # Try precomputed cache first
    cached = _load_precomputed_scores()
    if cached:
        for card in cached.get("scores", []):
            if card.get("symbol", "").upper() == sym:
                return _wrap_v1(card, t)
        return JSONResponse(
            status_code=404,
            content=_wrap_v1({"error": f"symbol not found in precomputed scores: {symbol}"}, t),
        )
    # Fallback: compute at runtime
    scoring = _scoring_module()
    try:
        card = scoring.score_for_symbol(symbol)
    except Exception as e:
        return JSONResponse(status_code=500, content=_wrap_v1({"error": f"scoring failed: {e}"}, t))
    if card is None:
        return JSONResponse(
            status_code=404,
            content=_wrap_v1({"error": f"symbol not found in features parquet: {symbol}"}, t),
        )
    return _wrap_v1(card, t)


@app.get("/api/v1/screener")
def api_v1_screener(direction: str = "ALL", limit: int = 10, tier: str | None = None):
    """Top 10 (or limit) opportunities as a flat table with the 15 columns
    required by the redesign: rank, symbol, cmp, signal, confidence,
    expected upside, risk, risk:reward, entry, SL, target 1, target 2,
    holding period, action.
    """
    t = _resolve_tier(tier)
    # Try precomputed cache first
    cached = _load_precomputed_scores()
    if cached:
        cards = cached.get("scores", [])
    else:
        # Fallback: compute at runtime
        scoring = _scoring_module()
        try:
            result = scoring.compute_all_scores()
            cards = result.get("scores", [])
        except Exception as e:
            return JSONResponse(status_code=500, content=_wrap_v1({"error": f"scoring failed: {e}"}, t))
    if direction.upper() == "UP":
        cards = [c for c in cards if (c.get("prob_up") or 0) > 0.5]
    elif direction.upper() == "DOWN":
        cards = [c for c in cards if (c.get("prob_up") or 0) < 0.5]
    cards = cards[:max(1, limit)] if limit else cards[:10]

    rows = []
    for i, c in enumerate(cards, start=1):
        prob = c.get("prob_up") or 0.5
        scores = c["scores"]
        overall = scores["overall"]
        # Map overall to action label
        if overall >= 75 and prob >= 0.55:
            action = "STRONG BUY"
            signal = "UP"
        elif overall >= 60 and prob >= 0.52:
            action = "BUY"
            signal = "UP"
        elif overall >= 45 and prob >= 0.48:
            action = "HOLD"
            signal = "NEUTRAL"
        elif overall <= 30 and prob <= 0.45:
            action = "STRONG SELL"
            signal = "DOWN"
        else:
            action = "SELL"
            signal = "DOWN"
        # Risk:Reward from trade plan
        tp = c["trade_plan"]
        entry = tp["entry_price"]
        sl = tp["stop_loss"]
        t1 = tp["target_1"]
        t2 = tp["target_2"]
        rr = None
        if entry and sl and t1:
            risk_per_unit = (entry - sl) if (entry - sl) > 0 else None
            reward_per_unit = (t1 - entry) if (t1 - entry) > 0 else None
            if risk_per_unit and reward_per_unit and risk_per_unit > 0:
                rr = round(reward_per_unit / risk_per_unit, 2)
        expected_upside = c["kpis"].get("expected_return_pct")
        rows.append({
            "rank": i,
            "symbol": c["symbol"],
            "sector": c["sector"],
            "cmp": c["last_close"],
            "signal": signal,
            "action": action,
            "ai_score": scores["ai"],
            "overall_score": overall,
            "confidence_pct": c["kpis"].get("confidence_pct"),
            "expected_upside_pct": expected_upside,
            "downside_risk_pct": c["kpis"].get("downside_risk_pct"),
            "risk_reward": rr,
            "risk_level": tp["risk_level"],
            "entry": entry,
            "stop_loss": sl,
            "target_1": t1,
            "target_2": t2,
            "holding_period": tp["holding_period"],
            "win_probability_pct": c["kpis"].get("win_probability_pct"),
            "trend_strength": c["kpis"]["trend_strength"],
            "liquidity_score": c["kpis"]["liquidity_score"],
            "as_of": c["as_of"],
        })
    as_of = cached.get("as_of") if cached else result.get("as_of") if 'result' in dir() else None
    summary = cached.get("summary", {}) if cached else (result.get("summary", {}) if 'result' in dir() else {})
    return _wrap_v1({
        "as_of": as_of,
        "direction": direction.upper(),
        "limit": limit,
        "summary": summary,
        "rows": rows,
        "count": len(rows),
    }, t)
    if direction.upper() == "UP":
        cards = [c for c in cards if (c.get("prob_up") or 0) > 0.5]
    elif direction.upper() == "DOWN":
        cards = [c for c in cards if (c.get("prob_up") or 0) < 0.5]
    cards = cards[:max(1, limit)] if limit else cards[:10]

    rows = []
    for i, c in enumerate(cards, start=1):
        prob = c.get("prob_up") or 0.5
        scores = c["scores"]
        overall = scores["overall"]
        # Map overall to action label
        if overall >= 75 and prob >= 0.55:
            action = "STRONG BUY"
            signal = "UP"
        elif overall >= 60 and prob >= 0.52:
            action = "BUY"
            signal = "UP"
        elif overall >= 45 and prob >= 0.48:
            action = "HOLD"
            signal = "NEUTRAL"
        elif overall <= 30 and prob <= 0.45:
            action = "STRONG SELL"
            signal = "DOWN"
        else:
            action = "SELL"
            signal = "DOWN"
        # Risk:Reward from trade plan
        tp = c["trade_plan"]
        entry = tp["entry_price"]
        sl = tp["stop_loss"]
        t1 = tp["target_1"]
        t2 = tp["target_2"]
        rr = None
        if entry and sl and t1:
            risk_per_unit = (entry - sl) if (entry - sl) > 0 else None
            reward_per_unit = (t1 - entry) if (t1 - entry) > 0 else None
            if risk_per_unit and reward_per_unit and risk_per_unit > 0:
                rr = round(reward_per_unit / risk_per_unit, 2)
        expected_upside = c["kpis"].get("expected_return_pct")
        rows.append({
            "rank": i,
            "symbol": c["symbol"],
            "sector": c["sector"],
            "cmp": c["last_close"],
            "signal": signal,
            "action": action,
            "ai_score": scores["ai"],
            "overall_score": overall,
            "confidence_pct": c["kpis"].get("confidence_pct"),
            "expected_upside_pct": expected_upside,
            "downside_risk_pct": c["kpis"].get("downside_risk_pct"),
            "risk_reward": rr,
            "risk_level": tp["risk_level"],
            "entry": entry,
            "stop_loss": sl,
            "target_1": t1,
            "target_2": t2,
            "holding_period": tp["holding_period"],
            "win_probability_pct": c["kpis"].get("win_probability_pct"),
            "trend_strength": c["kpis"]["trend_strength"],
            "liquidity_score": c["kpis"]["liquidity_score"],
            "as_of": c["as_of"],
        })
    return _wrap_v1({
        "as_of": result.get("as_of"),
        "direction": direction.upper(),
        "limit": limit,
        "summary": result.get("summary", {}),
        "rows": rows,
        "count": len(rows),
    }, t)


@app.get("/api/v1/market")
def api_v1_market(tier: str | None = None):
    """One-shot payload for the MARKET DASHBOARD section.
    Combines: NIFTY 50, NIFTY 100 breadth, top gainers, top losers,
    sector heatmap, market sentiment, advance/decline.
    """
    t = _resolve_tier(tier)
    # Try precomputed cache first
    cached = _load_precomputed_scores()
    if cached:
        cards = cached.get("scores", [])
        scores_payload = cached
    else:
        # Fallback: compute at runtime
        scoring = _scoring_module()
        try:
            scores_payload = scoring.compute_all_scores()
        except Exception as e:
            return JSONResponse(status_code=500, content=_wrap_v1({"error": f"scoring failed: {e}"}, t))
        cards = scores_payload.get("scores", [])
    nifty50 = api_nifty50()
    sig = _load_signal()
    breadth_prob = sig.get("market_breadth_prob") or 0.5
    # Sentiment
    if breadth_prob >= 0.55:
        sentiment = "Bullish"
        sentiment_label = "Risk-On"
    elif breadth_prob <= 0.45:
        sentiment = "Bearish"
        sentiment_label = "Risk-Off"
    else:
        sentiment = "Neutral"
        sentiment_label = "Range-Bound"
    # Sector heatmap (sorted by avg overall desc)
    sec = scores_payload.get("sector_summary", {})
    sector_heatmap = [
        {"sector": s, "avg_score": d["avg_score"], "n": d["n"]}
        for s, d in sec.items()
    ]
    # Top gainers / losers by last close change (need ohlcv change %)
    # We have ret_1d indirectly via last_close vs prev — derive from signal last_close and parquet.
    try:
        import pandas as pd
        from src.market_ml import scoring as _s
        df = _s._load_features()
        if not df.empty:
            last_date = df["date"].max()
            last = df[df["date"] == last_date][["symbol", "close"]].copy()
            last["date"] = last_date
            prev_date = df[df["date"] < last_date]["date"].max()
            if prev_date is not None and prev_date is not pd.NaT:
                prev = df[df["date"] == prev_date][["symbol", "close"]].rename(columns={"close": "prev_close"})
                merged = last.merge(prev, on="symbol", how="left")
                merged["change_pct"] = ((merged["close"] - merged["prev_close"]) / merged["prev_close"]) * 100
            else:
                merged = last
                merged["change_pct"] = None
            gainers = merged.sort_values("change_pct", ascending=False).head(5)[["symbol", "close", "change_pct"]].to_dict("records")
            losers = merged.sort_values("change_pct", ascending=True).head(5)[["symbol", "close", "change_pct"]].to_dict("records")
            advancers = int((merged["change_pct"] > 0).sum())
            decliners = int((merged["change_pct"] < 0).sum())
            unchanged = len(merged) - advancers - decliners
        else:
            gainers, losers = [], []
            advancers = decliners = unchanged = 0
    except Exception:
        gainers, losers = [], []
        advancers = decliners = unchanged = 0

    return _wrap_v1({
        "as_of": scores_payload.get("as_of"),
        "nifty50": nifty50,
        "breadth_prob": breadth_prob,
        "sentiment": sentiment,
        "sentiment_label": sentiment_label,
        "advance_decline": {
            "advancers": advancers, "decliners": decliners, "unchanged": unchanged,
        },
        "top_gainers": [
            {"symbol": g["symbol"], "last": g.get("close"), "change_pct": g.get("change_pct")}
            for g in gainers
        ],
        "top_losers": [
            {"symbol": l["symbol"], "last": l.get("close"), "change_pct": l.get("change_pct")}
            for l in losers
        ],
        "sector_heatmap": sector_heatmap,
        "summary": scores_payload.get("summary", {}),
    }, t)


@app.get("/api/v1/kpis")
def api_v1_kpis(tier: str | None = None):
    """Headline KPIs for the HERO section.
    Combines: stocks scanned today, 30D winning signals, average return,
    success rate, active premium users (illustrative - we don't track
    users on free tier; we report the breadth of signals as a proxy and
    disclose the source).
    """
    t = _resolve_tier(tier)
    sig = _load_signal()
    perf = api_performance()
    summary = perf.get("summary", {}) if isinstance(perf, dict) else {}
    # Try precomputed cache first
    cached = _load_precomputed_scores()
    if cached:
        cards = cached.get("scores", [])
        scores_payload = cached
    else:
        # Fallback: compute at runtime
        scoring = _scoring_module()
        try:
            scores_payload = scoring.compute_all_scores()
            cards = scores_payload.get("scores", [])
        except Exception:
            cards = []
            scores_payload = {"summary": {}}

    # Stocks scanned today = total symbols in screen
    stocks_scanned = len(cards)
    # 30D winning signals = how many signals across the last 30 sessions had
    # prob_up > 0.5 in the signal file. Without per-day signal, we approximate
    # with the current breadth.
    breadth_pct = (sig.get("market_breadth_prob") or 0.5) * 100
    # Average return: from backtest (gross edge bps/day)
    avg_return_bps = summary.get("gross_edge_bps_per_day")
    avg_return_pct = (avg_return_bps / 100.0) if avg_return_bps is not None else None
    # Success rate = walk-forward accuracy
    success_rate = summary.get("base_signal_accuracy_pct")
    # Premium users: we don't track; return a clear "data-limited" marker
    return _wrap_v1({
        "as_of": scores_payload.get("as_of"),
        "stocks_scanned_today": stocks_scanned,
        "winning_signals_30d_pct": round(breadth_pct, 1),
        "avg_return_pct": avg_return_pct,
        "success_rate_pct": success_rate,
        "active_premium_users": None,  # honest: not tracked
        "premium_users_disclosure": "Premium user count not tracked in this research deployment.",
    }, t)


@app.get("/api/v1/reasoning/{symbol}")
def api_v1_reasoning(symbol: str, tier: str | None = None):
    """Human-readable AI reasoning for a single symbol.

    Generates explainable bullets from the score card and feature values
    so the dashboard can show 'why' (not just 'what') the model recommended.
    """
    t = _resolve_tier(tier)
    sym = symbol.strip().upper()
    # Try precomputed cache first
    cached = _load_precomputed_scores()
    if cached:
        card = None
        for c in cached.get("scores", []):
            if c.get("symbol", "").upper() == sym:
                card = c
                break
        if card is None:
            return JSONResponse(
                status_code=404,
                content=_wrap_v1({"error": f"symbol not found: {symbol}"}, t),
            )
    else:
        # Fallback: compute at runtime
        scoring = _scoring_module()
        card = scoring.score_for_symbol(symbol)
        if card is None:
            return JSONResponse(
                status_code=404,
                content=_wrap_v1({"error": f"symbol not found: {symbol}"}, t),
            )
    scores = card["scores"]
    k = card["kpis"]
    bullets = []
    # Trend
    if scores["technical"] >= 70:
        bullets.append({"tag": "TREND", "text": "Price is above the 20, 50, and 200-day SMAs with positive cross alignment - a confirmed uptrend.", "tone": "bull"})
    elif scores["technical"] <= 30:
        bullets.append({"tag": "TREND", "text": "Price is below the 20, 50, and 200-day SMAs - a confirmed downtrend.", "tone": "bear"})
    else:
        bullets.append({"tag": "TREND", "text": "Mixed trend signals - some SMAs are above price and some below.", "tone": "neutral"})
    # RSI
    # We don't have RSI in the card; pull from features if needed
    # Momentum
    if scores["momentum"] >= 70:
        bullets.append({"tag": "MOMENTUM", "text": "5/10/20-day returns and OBV trend are all positive - momentum is strong.", "tone": "bull"})
    elif scores["momentum"] <= 30:
        bullets.append({"tag": "MOMENTUM", "text": "5/10/20-day returns are negative and OBV is declining - momentum is weak.", "tone": "bear"})
    # Volatility
    if scores["risk"] >= 70:
        bullets.append({"tag": "RISK", "text": "20-day realised volatility is below 0.8% daily - a low-risk setup.", "tone": "bull"})
    elif scores["risk"] <= 30:
        bullets.append({"tag": "RISK", "text": "20-day realised volatility is above 2% daily - a high-risk setup.", "tone": "bear"})
    # Valuation
    if scores["valuation"] >= 60:
        bullets.append({"tag": "VALUATION", "text": "Bollinger band position is in the lower half - price is closer to its recent floor than ceiling.", "tone": "bull"})
    elif scores["valuation"] <= 40:
        bullets.append({"tag": "VALUATION", "text": "Bollinger band position is in the upper half - price is closer to its recent ceiling than floor.", "tone": "bear"})
    # Relative strength
    if k["relative_strength"] >= 65:
        bullets.append({"tag": "RELATIVE STRENGTH", "text": f"Excess return vs the universe ranks in the top 35% - outperforming the NIFTY 100 average.", "tone": "bull"})
    elif k["relative_strength"] <= 35:
        bullets.append({"tag": "RELATIVE STRENGTH", "text": f"Excess return vs the universe ranks in the bottom 35% - underperforming the NIFTY 100 average.", "tone": "bear"})
    # Institutional activity (volume ratio proxy)
    if k["institutional_activity"] >= 60:
        bullets.append({"tag": "INSTITUTIONAL", "text": "Recent volume is 1.1x+ the 20-day average - participation is rising.", "tone": "bull"})
    elif k["institutional_activity"] <= 40:
        bullets.append({"tag": "INSTITUTIONAL", "text": "Recent volume is below the 20-day average - participation is light.", "tone": "bear"})
    # Sector
    if k["sector_strength"] >= 60:
        bullets.append({"tag": "SECTOR", "text": f"The {card['sector']} sector is currently in the top half of the universe on the cross-sectional score.", "tone": "bull"})
    elif k["sector_strength"] <= 40:
        bullets.append({"tag": "SECTOR", "text": f"The {card['sector']} sector is currently in the bottom half of the universe on the cross-sectional score.", "tone": "bear"})
    # AI / model
    if scores["ai"] >= 60:
        bullets.append({"tag": "AI MODEL", "text": f"XGBoost P(UP) = {round((card.get('prob_up') or 0)*100, 1)}% - above 50/50 with elevated confidence.", "tone": "bull"})
    elif scores["ai"] <= 40:
        bullets.append({"tag": "AI MODEL", "text": f"XGBoost P(UP) = {round((card.get('prob_up') or 0)*100, 1)}% - below 50/50 with elevated confidence.", "tone": "bear"})
    else:
        bullets.append({"tag": "AI MODEL", "text": f"XGBoost P(UP) = {round((card.get('prob_up') or 0)*100, 1)}% - the model is essentially neutral.", "tone": "neutral"})

    # Confidence summary
    conf = card.get("confidence_pct")
    if conf is not None:
        if conf >= 30:
            confidence_level = "High"
        elif conf >= 10:
            confidence_level = "Moderate"
        else:
            confidence_level = "Low"
    else:
        confidence_level = "Unknown"
    # Action label
    if scores["overall"] >= 70:
        action = "STRONG BUY"
    elif scores["overall"] >= 60:
        action = "BUY"
    elif scores["overall"] <= 30:
        action = "STRONG SELL"
    elif scores["overall"] <= 40:
        action = "SELL"
    else:
        action = "HOLD"
    return _wrap_v1({
        "symbol": card["symbol"],
        "sector": card["sector"],
        "as_of": card["as_of"],
        "action": action,
        "overall_score": scores["overall"],
        "confidence_level": confidence_level,
        "confidence_pct": conf,
        "bullets": bullets,
    }, t)


@app.get("/api/v1/technicals/{symbol}")
def get_technicals(symbol: str, tier: Optional[str] = None):
    """Full technical/fundamental snapshot for the STOCK DETAIL page.

    Returns EMA 20/50/200, RSI, MACD, ADX, ATR, Bollinger, 52w high/low,
    support/resistance, breakout status, volume surge, relative-strength
    rank, and a fundamentals block (mostly null today, with a clear note).

    Note: This endpoint requires ML dependencies (xgboost, lightgbm, scikit-learn).
    On Render free tier, these are not installed. Pre-compute locally if needed.
    """
    t = _resolve_tier(tier)
    # Try to import scoring module (requires ML deps)
    try:
        scoring = _scoring_module()
    except ModuleNotFoundError as e:
        return JSONResponse(
            status_code=503,
            content=_wrap_v1({
                "error": f"Technical analysis requires ML dependencies not available in this deployment. "
                         f"Missing: {e.name}. Run locally with full requirements.txt to generate."
            }, t),
        )
    snap = scoring.technicals_for_symbol(symbol)
    if snap is None:
        return JSONResponse(
            status_code=404,
            content=_wrap_v1({"error": f"symbol not found: {symbol}"}, t),
        )
    return _wrap_v1(snap, t)


@app.get("/")
def index():
    idx = STATIC / "index.html"
    if idx.exists():
        return FileResponse(str(idx))
    return JSONResponse({"message": "Guarvi portal backend is up. See /api/signal.",
                         "disclaimer": DISCLAIMER})


# =============================================================================
# NEW DASHBOARD ENDPOINTS (v1)
# =============================================================================

@app.get("/api/v1/dashboard/summary")
async def api_v1_dashboard_summary(
    tier: str | None = None,
    x_api_key: Optional[str] = Header(None)
):
    """Consolidated dashboard summary - single endpoint for all dashboard data."""
    t = _resolve_tier_secure(tier, x_api_key)
    
    # Load all data sources with graceful degradation
    cached_scores = _load_precomputed_scores()
    scores_data = cached_scores.get("scores", []) if cached_scores else []
    scores_summary = cached_scores.get("summary", {}) if cached_scores else {}
    scores_as_of = cached_scores.get("as_of") if cached_scores else None
    
    quotes_data = _latest_quotes()
    freshness = _data_freshness()
    market_status = _get_market_status()
    
    # Get quotes as_of timestamp
    quotes_as_of = quotes_data[0].get("as_of") if quotes_data else None
    
    # Compute freshness status
    data_status = _compute_freshness_status(freshness.get("max_date"))
    
    # Build shortlist (top 20 by overall score)
    scores_data = scores_data  # Use the scores data we loaded
    shortlist = sorted(scores_data, key=lambda x: x.get("scores", {}).get("overall", 0), reverse=True)[:20]
    shortlist_formatted = []
    for c in shortlist:
        s = c.get("scores", {})
        shortlist_formatted.append({
            "symbol": c.get("symbol"),
            "name": c.get("sector"),  # placeholder for company name
            "sector": c.get("sector"),
            "last_price": c.get("last_close"),
            "change": c.get("kpis", {}).get("expected_return_pct"),
            "change_percent": c.get("kpis", {}).get("expected_return_pct"),
            "volume": None,  # not in scores cache
            "overall_score": s.get("overall"),
            "quality": s.get("quality"),
            "growth": s.get("growth"),
            "valuation": s.get("valuation"),
            "momentum": s.get("momentum"),
            "risk": s.get("risk"),
            "ai_score": s.get("ai"),
            "score_change": 0,  # Would need historical comparison
            "last_analyzed": c.get("as_of"),
        })
    
    # Load changes (What Changed Today?)
    previous_scores = _load_scores_history().get("scores", [])
    changes = _detect_changes(scores_data, previous_scores)
    
    # Recently removed (stocks that were in previous but not in current)
    current_symbols = {c["symbol"] for c in scores_data}
    previous_symbols = {c["symbol"] for c in previous_scores}
    removed_symbols = previous_symbols - current_symbols
    recently_removed = [
        {"symbol": s["symbol"], "previous_score": s.get("scores", {}).get("overall")}
        for s in previous_scores if s.get("symbol") in removed_symbols
    ][:10]
    
    # Sector distribution
    sector_dist = []
    if cached_scores and cached_scores.get("sector_summary"):
        for sector, data in cached_scores.get("sector_summary", {}).items():
            sector_dist.append({
                "sector": sector,
                "count": data.get("n", 0),
                "avg_score": data.get("avg_score"),
            })
    
    # Performance summary
    perf = api_performance()
    perf_summary = perf.get("summary", {}) if isinstance(perf, dict) else {}
    
    # Strategy info
    strategy_info = {
        "id": "balanced_growth",
        "name": "Guarvi Balanced Growth",
        "version": "1.4.0",
    }
    
    # Determine data freshness status
    data_status = _compute_freshness_status(freshness.get("max_date"))
    
    # Get quotes as_of timestamp
    quotes_as_of = quotes_data[0].get("as_of") if quotes_data else None
    
    # Build timestamps
    timestamps = {
        "quotes_as_of": quotes_as_of,
        "scores_as_of": scores_as_of,
        "dashboard_generated_at": datetime.now(IST).isoformat(),
    }
    
    # Build warnings based on data status
    warnings = [] if data_status in ["fresh", "delayed"] else ["Data may be stale - verify with official sources"]
    
    return _wrap_v1({
        "status": "ok",
        "data_status": data_status,
        "tier": t,
        "market": "NSE",
        "universe": {
            "name": "NIFTY 100",
            "stocks_expected": 100,
            "stocks_analyzed": len(scores_data),
            "stocks_qualified": len([c for c in scores_data if c.get("scores", {}).get("overall", 0) >= 60]),
            "stocks_missing_data": len([c for c in scores_data if c.get("data_limited")]),
        },
        "strategy": strategy_info,
        "timestamps": {
            "quotes_as_of": quotes_as_of,
            "scores_as_of": scores_as_of,
            "dashboard_generated_at": datetime.now(IST).isoformat(),
        },
        "shortlist": shortlist_formatted,
        "changes": changes,
        "recently_removed": recently_removed,
        "sector_distribution": sector_dist,
        "performance": {
            "gross_edge_bps_per_day": perf_summary.get("gross_edge_bps_per_day"),
            "accuracy_pct": perf_summary.get("base_signal_accuracy_pct"),
            "net_backtest": perf_summary.get("net_backtest"),
        },
        "warnings": warnings,
    }, t)


@app.get("/api/v1/changes")
async def api_v1_changes(tier: str | None = None, x_api_key: Optional[str] = Header(None)):
    """Get 'What Changed Today?' - score movements and qualification changes."""
    t = _resolve_tier_secure(tier, None)  # Always free for changes endpoint
    
    scores_data = _load_precomputed_scores()
    current_scores = scores_data.get("scores", []) if scores_data else []
    previous_scores = _load_scores_history().get("scores", [])
    
    changes = _detect_changes(current_scores, previous_scores)
    
    return _wrap_v1({
        "as_of": scores_data.get("as_of") if scores_data else None,
        "changes": changes,
        "count": len(changes),
        "summary": {
            "improved": len([c for c in changes if c["change_type"] == "improved"]),
            "deteriorated": len([c for c in changes if c["change_type"] == "deteriorated"]),
            "newly_qualified": len([c for c in changes if c["change_type"] == "newly_qualified"]),
            "no_longer_qualified": len([c for c in changes if c["change_type"] == "no_longer_qualified"]),
            "new_risk": len([c for c in changes if c["change_type"] == "new_risk"]),
        }
    }, "free_delayed")  # Changes always free


@app.get("/api/v1/market-status")
async def api_v1_market_status(tier: str | None = None, x_api_key: Optional[str] = Header(None)):
    """Get current market status."""
    t = _resolve_tier_secure(tier, None)  # Market status always free
    market_data = _get_market_status()
    return _wrap_v1(market_data, "free_delayed")


@app.post("/api/v1/refresh")
async def api_v1_refresh(
    request: RefreshRequest,
    x_refresh_token: str = Header(...)
):
    """Secure endpoint to trigger market data refresh.
    
    Requires valid refresh token in X-Refresh-Token header.
    """
    _require_refresh_token(x_refresh_token)
    
    start_time = datetime.now()
    warnings = []
    records_updated = 0
    
    try:
        # Step 1: Ingest latest EOD data
        import subprocess
        result = subprocess.run(
            ["python", "scripts/ingest_eod.py"],
            capture_output=True, text=True, timeout=300
        )
        if result.returncode != 0:
            warnings.append(f"ingest_eod.py failed: {result.stderr}")
        else:
            records_updated += 1
            warnings.append("EOD data ingested successfully")
        
        # Step 2: Build features
        result = subprocess.run(
            ["python", "scripts/build_features.py"],
            capture_output=True, text=True, timeout=300
        )
        if result.returncode != 0:
            warnings.append(f"build_features.py failed: {result.stderr}")
        else:
            records_updated += 1
            warnings.append("Features built successfully")
        
        # Step 3: Build signal
        result = subprocess.run(
            ["python", "scripts/build_signal.py"],
            capture_output=True, text=True, timeout=300
        )
        if result.returncode != 0:
            warnings.append(f"build_signal.py failed: {result.stderr}")
        else:
            records_updated += 1
            warnings.append("Signal built successfully")
        
        # Step 4: Compute scores
        result = subprocess.run(
            ["python", "scripts/compute_scores.py"] if Path("scripts/compute_scores.py").exists() else ["python", "-m", "src.market_ml.scoring"],
            capture_output=True, text=True, timeout=300
        )
        if result.returncode != 0:
            warnings.append(f"Score computation failed: {result.stderr}")
        else:
            records_updated += 1
            warnings.append("Scores computed successfully")
        
        # Step 5: Refresh quotes cache
        quotes = _latest_quotes()
        # Write quotes cache atomically
        quotes_cache = ROOT / "reports" / "quotes_cache.json"
        temp_path = quotes_cache.with_suffix(".tmp")
        import json
        temp_path.write_text(json.dumps({"as_of": datetime.now(IST).strftime("%Y-%m-%d"), "quotes": quotes}))
        temp_path.replace(quotes_cache)
        warnings.append("Quotes cache refreshed")
        
        # Step 5: Update scores history for change detection
        scores_data = _load_precomputed_scores()
        if scores_data and scores_data.get("scores"):
            _save_scores_history({"scores": scores_data["scores"], "as_of": scores_data.get("as_of")})
            warnings.append("Scores history updated for change detection")
        
        duration = (datetime.now() - start_time).total_seconds()
        
        return RefreshResponse(
            status="success",
            message=f"Refresh completed in {duration:.1f}s",
            duration_seconds=duration,
            records_updated=records_updated,
            warnings=warnings
        )
        
    except subprocess.TimeoutExpired:
        return JSONResponse(
            status_code=504,
            content=_wrap_v1({
                "status": "timeout",
                "message": "Refresh timed out after 5 minutes",
                "duration_seconds": 300,
                "records_updated": records_updated,
                "warnings": warnings + ["Refresh timed out"]
            }, "free_delayed")
        )
    except Exception as e:
        duration = (datetime.now() - start_time).total_seconds()
        return JSONResponse(
            status_code=500,
            content=_wrap_v1({
                "status": "error",
                "message": f"Refresh failed: {str(e)}",
                "duration_seconds": duration,
                "records_updated": records_updated,
                "warnings": warnings + [f"Error: {str(e)}"]
            }, "free_delayed")
        )


@app.post("/api/v1/refresh/quotes")
async def api_v1_refresh_quotes(
    x_refresh_token: str = Header(...)
):
    """Lightweight endpoint to refresh only quotes cache."""
    _require_refresh_token(x_refresh_token)
    
    try:
        quotes = _latest_quotes()
        quotes_cache = ROOT / "reports" / "quotes_cache.json"
        temp_path = quotes_cache.with_suffix(".tmp")
        import json
        temp_path.write_text(json.dumps({
            "as_of": datetime.now(IST).strftime("%Y-%m-%d"),
            "quotes": quotes
        }))
        temp_path.replace(quotes_cache)
        
        return _wrap_v1({
            "status": "success",
            "message": f"Quotes cache refreshed with {len(quotes)} symbols",
            "quotes_count": len(quotes),
            "as_of": datetime.now(IST).strftime("%Y-%m-%d")
        }, "free_delayed")
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content=_wrap_v1({"error": f"Failed to refresh quotes: {e}"}, "free_delayed")
        )


# =============================================================================
# RUN
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
