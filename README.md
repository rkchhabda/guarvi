# Guarvi — AI-Powered Stock Research and Monitoring

> **Find fundamentally strong Indian stocks before they become obvious**

Guarvi analyzes financial quality, growth, valuation, momentum, risk and governance to create explainable stock research shortlists for Indian investors.

---

## Architecture

```
guarvi/
├── config/                 # Configuration files
│   ├── data.yaml           # Data collection config (universe, dates, providers)
│   ├── costs.yaml          # Backtest transaction cost parameters
│   └── pricing.yaml        # Central pricing & entitlements config
├── web/                    # FastAPI web application
│   ├── main.py             # API endpoints (v1 + legacy)
│   ├── static/             # Frontend assets
│   │   ├── index.html      # Redesigned landing page
│   │   ├── styles.css      # Light theme design system
│   │   ├── methodology.html
│   │   ├── data-sources.html
│   │   ├── limitations.html
│   │   ├── terms.html
│   │   ├── privacy.html
│   │   ├── refunds.html
│   │   └── grievances.html
│   ├── requirements.txt    # Web dependencies
│   └── __init__.py
├── src/
│   ├── data/               # Data loaders
│   │   ├── nse_loader.py   # NSE live data (no auth required)
│   │   ├── jugaad_loader.py # Historical EOD data (jugaad-data)
│   │   └── __init__.py
│   └── market_ml/          # ML pipeline
│       ├── scoring.py      # BUY DECISION ENGINE (6 factors + 14 KPIs)
│       ├── feature_engineering.py
│       ├── model.py
│       ├── backtest.py
│       └── ...
├── scripts/                # Data pipelines & utilities
│   ├── fetch_live_data.py  # CLI for live NSE data
│   ├── build_signal.py     # Build daily signal
│   ├── ingest_eod.py       # Ingest EOD data
│   └── ...
├── data/                   # Data storage
│   ├── raw/                # Raw CSV/parquet from sources
│   ├── interim/            # Normalized intermediate data
│   ├── processed/          # Final features & scores (parquet)
│   └── live/               # Live quotes cache
├── reports/                # Generated reports & caches
│   ├── live_signal.json    # Daily signal
│   ├── precomputed_scores.json # Factor scores cache
│   ├── backtest_costs.json # Cost-aware backtest
│   └── quotes_cache.json   # Live quotes cache
├── tests/                  # Pytest suite
├── .env.example            # Environment variables template
├── requirements.txt        # Core dependencies
├── render.yaml             # Render deployment config
└── README.md               # This file
```

---

## Quick Start

### Prerequisites
- Python 3.11+
- 2GB+ RAM (for parquet operations)
- Internet connection (for NSE data)

### Installation

```bash
# Clone
git clone <repo-url>
cd Guarvi

# Install core dependencies
pip install -r requirements.txt

# Install web dependencies
pip install -r web/requirements.txt
```

### Configuration

```bash
# Copy environment template
cp .env.example .env

# Edit .env with your values (see below)
```

### Run Locally

```bash
# Start API server
cd web && python main.py

# Or with uvicorn
uvicorn web.main:app --reload --port 8000

# Visit http://localhost:8000
```

### Run CLI Tools

```bash
# Fetch live quotes
python scripts/fetch_live_data.py --symbols RELIANCE TCS HDFCBANK

# Fetch market status
python scripts/fetch_live_data.py --market-status

# Build daily signal
python scripts/build_signal.py

# Ingest EOD data
python scripts/ingest_eod.py
```

---

## Environment Variables

Create a `.env` file from `.env.example`:

```bash
# NSE API (no auth required for basic usage)
NSE_CACHE_DIR=./nse_data          # Directory for session/cookie cache
NSE_SERVER_MODE=true              # Use HTTP/2 for server/cloud environments

# Groww API (DISABLED - replaced by NSE)
# GROWW_API_KEY=your_api_key
# GROWW_SECRET=your_secret
# GROWW_STATIC_IP=your_whitelisted_ip

# Razorpay (for payments - not yet implemented)
# RAZORPAY_KEY_ID=your_key_id
# RAZORPAY_KEY_SECRET=your_secret
# RAZORPAY_WEBHOOK_SECRET=your_webhook_secret

# Application
SECRET_KEY=your_random_secret_key  # For JWT tokens
ENVIRONMENT=development            # development|production
```

---

## API Endpoints

### v1 (Tiered Access)

| Endpoint | Description | Tier |
|----------|-------------|------|
| `GET /api/v1/access` | Service metadata & route list | Free |
| `GET /api/v1/signal` | Daily directional signal | Free/Live |
| `GET /api/v1/screen` | Filtered screen by direction | Free/Live |
| `GET /api/v1/quotes` | Live LTP for NIFTY-100 | Free/Live |
| `GET /api/v1/symbol/{symbol}` | Deep-dive card for single ticker | Free/Live |
| `GET /api/v1/performance` | Research track-record | Free/Live |
| `GET /api/v1/backtest` | Cost-aware backtest | Free/Live |
| `GET /api/v1/freshness` | Data freshness snapshot | Free/Live |
| `GET /api/v1/nifty50` | NIFTY 50 index level | Free/Live |
| `GET /api/v1/now` | Server time + freshness | Free/Live |
| `GET /api/v1/scores` | All 6 factor scores + 14 KPIs | Free/Live |
| `GET /api/v1/scores/{symbol}` | Single symbol score card | Free/Live |
| `GET /api/v1/screener` | Top 10 opportunities table | Free/Live |
| `GET /api/v1/market` | Market dashboard payload | Free/Live |
| `GET /api/v1/kpis` | Hero KPIs | Free/Live |
| `GET /api/v1/reasoning/{symbol}` | AI reasoning bullets | Free/Live |
| `GET /api/v1/technicals/{symbol}` | Full technicals + 52w range | Free/Live |

**Tier Parameter**: `?tier=free_delayed` (default) or `?tier=live`

### Legacy (Unversioned)

| Endpoint | Description |
|----------|-------------|
| `GET /api/signal` | Daily signal |
| `GET /api/screen` | Filtered screen |
| `GET /api/quotes` | Live quotes |
| `GET /api/symbol/{symbol}` | Symbol deep-dive |
| `GET /api/performance` | Performance summary |
| `GET /api/backtest` | Backtest results |
| `GET /api/freshness` | Data freshness |
| `GET /api/nifty50` | NIFTY 50 index |
| `GET /api/now` | Server time |

---

## Data Pipeline

```
NSE India APIs
     │
     ▼
scripts/ingest_eod.py ──▶ data/raw/nse/*.csv
     │
     ▼
scripts/build_features.py ──▶ data/processed/nifty100_features.parquet
     │
     ▼
scripts/build_signal.py ──▶ reports/live_signal.json
     │
     ▼
scripts/compute_scores.py ──▶ reports/precomputed_scores.json
```

### Key Data Files

| File | Description | Updated |
|------|-------------|---------|
| `data/processed/nifty100_ohlcv.parquet` | Daily OHLCV for NIFTY 100 | Daily |
| `data/processed/nifty100_features.parquet` | Engineered features | Daily |
| `reports/live_signal.json` | Daily directional signal | Daily |
| `reports/precomputed_scores.json` | Factor scores + KPIs | Daily |
| `reports/quotes_cache.json` | Live quotes cache | On-demand |
| `reports/backtest_costs.json` | Cost-aware backtest | On-demand |

---

## Frontend

The landing page (`web/static/index.html`) is a single-page application with:

- **Hero**: Value prop, CTAs, live KPIs
- **Market Dashboard**: NIFTY 50, breadth, sentiment, sector heatmap, top movers
- **Factor Scores**: 6-factor breakdown with live data
- **Strategy Packs**: 7 pre-built strategies with live counts
- **What Changed Today**: Score movements & alerts
- **Pricing**: Monthly/annual toggle, 3 tiers
- **Compliance**: Methodology, data sources, limitations links

### Design System

- **Colors**: Light theme (`#F7F9FC` bg, `#0F766E` primary teal)
- **Typography**: Inter (UI), JetBrains Mono (numbers)
- **Components**: Cards, badges, tables, score bars, reasoning lists
- **Responsive**: Mobile-first, breakpoints at 768px/1024px
- **Accessibility**: WCAG 2.1 AA, semantic HTML, focus visible

---

## Deployment (Render)

### Render Blueprint (`render.yaml`)

```yaml
services:
  - type: web
    name: guarvi-api
    env: python
    region: singapore
    plan: free
    buildCommand: "pip install -r web/requirements.txt"
    startCommand: "cd web && python main.py"
    envVars:
      - key: PYTHON_VERSION
        value: "3.11.0"
    healthCheckPath: /health
    autoDeploy: true
```

### Required Environment Variables (Render Dashboard)

| Variable | Required | Description |
|----------|----------|-------------|
| `SECRET_KEY` | Yes | Random string for JWT |
| `ENVIRONMENT` | Yes | `production` |
| `RAZORPAY_KEY_ID` | No | For payments |
| `RAZORPAY_KEY_SECRET` | No | For payments |
| `RAZORPAY_WEBHOOK_SECRET` | No | For webhooks |

---

## Testing

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test file
python -m pytest tests/test_api_v1.py -v

# Run with coverage
python -m pytest tests/ --cov=src --cov=web
```

### Test Results (API v1)

```
13 passed:
  ✓ test_v1_access_lists_routes
  ✓ test_v1_tiers_defined
  ✓ test_v1_signal_includes_envelope
  ✓ test_v1_quotes_free_tier_uses_parquet
  ✓ test_v1_quotes_live_tier_falls_back_to_parquet
  ✓ test_v1_unknown_tier_falls_back_to_free
  ✓ test_v1_symbol_404_envelope
  ✓ test_v1_freshness_envelope
  ✓ test_v1_now_envelope
  ✓ test_v1_performance_envelope
  ✓ test_v1_nifty50_envelope
  ✓ test_v1_backtest_envelope
  ✓ test_unversioned_routes_still_work
```

---

## Compliance

- ✅ No SEBI registration claimed
- ✅ No guaranteed returns language
- ✅ Clear risk disclosures on every page
- ✅ Methodology, data sources, limitations documented
- ✅ Terms of Use, Privacy Policy, Refund Policy
- ✅ Grievance Officer contact (IT Rules 2021)
- ✅ No personalized investment advice
- ✅ No portfolio allocation recommendations

---

## Project Structure Details

### Core ML Pipeline (`src/market_ml/`)

| Module | Purpose |
|--------|---------|
| `scoring.py` | BUY DECISION ENGINE — 6 factors + 14 KPIs |
| `feature_engineering.py` | 100+ technical features from OHLCV |
| `model.py` | XGBoost classifier training |
| `backtest.py` | Cost-aware walk-forward backtest |
| `feature_engineering.py` | Feature construction |
| `labels.py` | Target variable construction |

### Data Loaders (`src/data/`)

| Loader | Source | Auth |
|--------|--------|------|
| `nse_loader.py` | NSE India (live) | None |
| `jugaad_loader.py` | NSE bhavcopy (historical) | None |
| `groww_loader.py` | Groww API (DISABLED) | API Key + Static IP |

---

## Known Limitations

1. **Python 3.14 + pyarrow 25 + pandas 2.2.3** — Parquet reading may hang in some environments. Mitigation: precomputed caches (`precomputed_scores.json`, `quotes_cache.json`).
2. **No fundamentals for all stocks** — Factor scores use price/volume proxies where PE/ROE unavailable.
3. **Model edge is small** — ~2 bps/day gross; not profitable net of Indian retail costs.
4. **No intraday data** — All signals daily frequency only.
5. **Payments not implemented** — Razorpay integration scaffolded but not wired.

---

## Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Run tests (`python -m pytest tests/ -v`)
4. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

---

## License

Proprietary — All rights reserved. See [Terms of Use](/terms).

---

## Support

- **Documentation**: `/docs` (FastAPI auto-generated)
- **API Reference**: `/api/v1/access`
- **Issues**: GitHub Issues
- **Email**: `support@guarvi.com`
- **Grievances**: `grievances@guarvi.com`