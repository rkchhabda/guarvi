#!/usr/bin/env python
"""Script to fetch live market data using NSE library (NseIndiaApi).

This script demonstrates how to use the NSELiveLoader to fetch
real-time market data for symbols in your universe.

Usage:
    python scripts/fetch_live_data.py --symbols RELIANCE TCS INFY
    python scripts/fetch_live_data.py --universe nifty100 --interval day
    python scripts/fetch_live_data.py --symbols RELIANCE --quote-only
    python scripts/fetch_live_data.py --market-status
    python scripts/fetch_live_data.py --gainers --index "NIFTY 50" --count 10
"""

import argparse
import logging
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data.nse_loader import create_nse_loader


def setup_logging(verbose: bool = False):
    """Setup logging configuration."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )


def load_symbols_from_config(config_path: str = "config/data.yaml") -> list[str]:
    """Load symbols from the data configuration."""
    import yaml
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, encoding="utf-8") as fh:
        config = yaml.safe_load(fh) or {}
    
    symbols_file = Path(config.get("symbols_file", "config/nifty100_symbols.csv"))
    if not symbols_file.exists():
        raise FileNotFoundError(f"Symbols file not found: {symbols_file}")
    
    import pandas as pd
    df = pd.read_csv(symbols_file)
    col = "symbol" if "symbol" in df.columns else df.columns[0]
    symbols = df[col].dropna().astype(str).str.strip().tolist()
    return [s for s in symbols if s]


def main():
    parser = argparse.ArgumentParser(description="Fetch live market data from NSE (no auth required)")
    parser.add_argument(
        "--symbols", "-s",
        nargs="+",
        help="Trading symbols to fetch (e.g., RELIANCE TCS INFY)"
    )
    parser.add_argument(
        "--universe", "-u",
        choices=["nifty100"],
        help="Predefined universe to fetch"
    )
    parser.add_argument(
        "--interval", "-i",
        default="day",
        choices=["day"],
        help="Candle interval for OHLCV data (nse library supports daily)"
    )
    parser.add_argument(
        "--quote-only", "-q",
        action="store_true",
        help="Fetch only live quotes (no OHLCV)"
    )
    parser.add_argument(
        "--ohlcv-only", "-o",
        action="store_true",
        help="Fetch only OHLCV data (no quotes)"
    )
    parser.add_argument(
        "--save", "-S",
        action="store_true",
        help="Save data to CSV files"
    )
    parser.add_argument(
        "--config", "-c",
        default="config/data.yaml",
        help="Path to data configuration file"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging"
    )
    parser.add_argument(
        "--market-status", "-m",
        action="store_true",
        help="Fetch market status for all NSE segments"
    )
    parser.add_argument(
        "--gainers", "-g",
        action="store_true",
        help="Fetch top gainers"
    )
    parser.add_argument(
        "--losers", "-l",
        action="store_true",
        help="Fetch top losers"
    )
    parser.add_argument(
        "--index", "-x",
        default="NIFTY 50",
        help="Index for gainers/losers (default: NIFTY 50)"
    )
    parser.add_argument(
        "--count", "-n",
        type=int,
        default=10,
        help="Number of gainers/losers to fetch (default: 10)"
    )
    parser.add_argument(
        "--from-date", "-f",
        help="Start date for OHLCV data (YYYY-MM-DD, default: 5 days ago)"
    )
    parser.add_argument(
        "--to-date", "-t",
        help="End date for OHLCV data (YYYY-MM-DD, default: today)"
    )
    
    args = parser.parse_args()
    setup_logging(args.verbose)
    
    logger = logging.getLogger(__name__)
    
    # Determine symbols to fetch (if not market-status/gainers/losers)
    symbols = []
    if args.symbols:
        symbols = args.symbols
    elif args.universe == "nifty100":
        symbols = load_symbols_from_config(args.config)
        logger.info(f"Loaded {len(symbols)} symbols from NIFTY100 universe")
    elif not (args.market_status or args.gainers or args.losers):
        parser.error("Either --symbols, --universe, --market-status, --gainers, or --losers must be specified")
    
    # Create loader
    loader = create_nse_loader(args.config)
    
    # Initialize
    if not loader.initialize():
        logger.error("Failed to initialize NSE API.")
        sys.exit(1)
    
    # Market status
    if args.market_status:
        logger.info("Fetching market status...")
        status = loader.get_market_status()
        if status:
            print("\n=== Market Status ===")
            for segment in status.get("segments", []):
                print(f"  {segment.get('market', 'N/A')}: {segment.get('marketStatus', 'N/A')} "
                      f"(Index: {segment.get('index', 'N/A')} = {segment.get('last', 'N/A')} "
                      f"({segment.get('percentChange', 'N/A')}%))")
        else:
            logger.warning("No market status data available")
        return
    
    # Top gainers
    if args.gainers:
        logger.info(f"Fetching top {args.count} gainers for {args.index}...")
        gainers = loader.get_top_gainers(args.index, args.count)
        if gainers:
            print(f"\n=== Top {args.count} Gainers ({args.index}) ===")
            for i, g in enumerate(gainers, 1):
                print(f"  {i}. {g.get('symbol', 'N/A')}: {g.get('lastPrice', 'N/A')} "
                      f"({g.get('pChange', 'N/A')}%)")
        else:
            logger.warning("No gainers data available")
        return
    
    # Top losers
    if args.losers:
        logger.info(f"Fetching top {args.count} losers for {args.index}...")
        losers = loader.get_top_losers(args.index, args.count)
        if losers:
            print(f"\n=== Top {args.count} Losers ({args.index}) ===")
            for i, l in enumerate(losers, 1):
                print(f"  {i}. {l.get('symbol', 'N/A')}: {l.get('lastPrice', 'N/A')} "
                      f"({l.get('pChange', 'N/A')}%)")
        else:
            logger.warning("No losers data available")
        return
    
    logger.info(f"Fetching live data for {len(symbols)} symbols...")
    
    # Fetch quotes
    if not args.ohlcv_only:
        logger.info("Fetching live quotes...")
        quotes = loader.get_multiple_quotes(symbols)
        logger.info(f"Successfully fetched quotes for {len(quotes)} symbols")
        
        for symbol, quote in quotes.items():
            print(f"\n{symbol}:")
            print(f"  Last Price: {quote['last_price']}")
            print(f"  Change: {quote['change']:.2f} ({quote['change_percent']:.2f}%)")
            print(f"  Volume: {quote['volume']}")
            print(f"  Open: {quote['open']}, High: {quote['high']}, Low: {quote['low']}, Close: {quote['close']}")
            
            if args.save:
                loader.save_live_data(quote, symbol, "quote")
    
    # Fetch OHLCV
    if not args.quote_only:
        logger.info(f"Fetching live OHLCV data (interval: {args.interval})...")
        for symbol in symbols:
            ohlcv = loader.get_live_ohlcv(
                symbol, 
                interval=args.interval,
                from_date=args.from_date,
                to_date=args.to_date
            )
            if ohlcv is not None and len(ohlcv) > 0:
                logger.info(f"{symbol}: {len(ohlcv)} candles fetched")
                print(f"\n{symbol} OHLCV (last 5 candles):")
                print(ohlcv.tail().to_string(index=False))
                
                if args.save:
                    loader.save_live_data(ohlcv, symbol, "ohlcv")
            else:
                logger.warning(f"{symbol}: No OHLCV data available")
    
    logger.info("Done!")


if __name__ == "__main__":
    main()