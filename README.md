# Breakout Scanner

Scans NSE stocks for price breakouts, scores each 0-100, writes an Excel report
and emails it. Educational tool only, not investment advice.

## Run it

```bash
pip install -r requirements.txt
python -m src.main                      # full universe
python -m src.main --symbols TCS,INFY   # just these
python -m pytest                        # offline tests (pip install pytest)
```

## Structure

```
config/settings.py              every threshold, weight and action band; most
                                can be overridden by environment variable / .env
data/input/watchlist.txt        optional symbols; any entry replaces the universe
src/
  main.py                       entry point: runs the steps below in order
  data/nse_fetcher.py           universe, price history, fundamentals
  screener/breakout_engine.py   setup type, gate flags, price/liquidity screen
  scorer/true_quality.py        10-part score, penalties, fundamentals bonus, rank
  reports/excel_generator.py    6-sheet workbook, one builder per sheet
  utils/
    engines.py                  optional imports of TA-Lib / pandas-ta-classic
    indicators.py               RSI, EMA, MACD, ADX, ATR ... one function each
    confluence.py               ~220 indicators voted down to one 0-100 number
    logger.py                   console + daily file in logs/
send_email.py                   emails the newest report (Gmail SMTP)
tests/test_pipeline.py          offline tests
.github/workflows/daily-scan.yml  schedule: scan, upload artifact, email
breakout-scanner (3).zip        original August version; not used by the code
```

## Data flow

```
main.run_scan
 1 nse_fetcher.fetch_market_data      one snapshot row per symbol (threaded)
     get_universe    watchlist > full NSE > NIFTY 500 > 20 hardcoded names
     _load_bars      400 calendar days of daily bars from Yahoo
     _snapshot       price, breakout level, indicators, confluence, rel. strength
 2 breakout_engine.detect_breakouts   + pct_above, setup_type, live_status, flags
 3 breakout_engine.screen             keep close >= 25 and turnover >= 5 crore
 4 true_quality.score                 + components, penalty, final_score, action
 5 nse_fetcher.fetch_fundamentals     top 60 by score only
 6 true_quality.apply_fundamental_adjustment   -3..+10, then re-rank
 7 excel_generator.generate_report    data/output/breakout_scan_<date>_<session>.xlsx
send_email.py                         separate step, picks up the file from 7
```

## Calculations

Breakout level = highest close of the previous 60 bars, excluding the latest.

| Setup (first match wins) | Rule |
|---|---|
| Failed | close below level |
| Extended | more than 5% above, or RSI >= 75 |
| Strong Fresh | <= 1% above, volume >= 5x, RSI < 70 |
| Fresh | <= 2% above, volume >= 5x, RSI < 70 |
| Solid | <= 3% above, volume >= 3x |
| Extended | everything else |

| Score part | Max | Full marks when |
|---|---|---|
| Entry checks | 17 | <= 2% above level, RSI < 70, turnover >= 5 cr, price >= 25 |
| Confluence | 15 | every directional indicator category is bullish |
| Momentum | 13 | MACD histogram > 0 (half) and ADX >= 40 (half) |
| Trend alignment | 9 | close > EMA50 >= EMA200 |
| Liquidity | 9 | turnover >= 200 cr |
| Relative strength | 9 | beats Nifty by 15 points over 20 days |
| RSI health | 8 | RSI <= 55 |
| Proximity | 8 | at (or below) the breakout level |
| Live status | 8 | at/above level and not below previous close |
| Volume | 4 | 10x average |

Penalty: failed breakout -15. Fundamentals bonus: ROE up to +4, debt/equity up
to +3, earnings growth up to +3, P/E above 60 -3.

| Score | Action | Suggested size |
|---|---|---|
| 80+ | BUY NOW | 5-7% of capital |
| 65+ | BUY | 3-5% |
| 50+ | WATCH | paper trade |
| 35+ | AVOID | none |
| below 35 | SKIP | none |

Trade levels: stop 1.5% below close; targets at 2x and 3.5x that risk.

## Known issues

These change signals or reports, so they are documented rather than silently fixed.

1. **Volume barely matters.** It is worth 4 points of 100 and is not a gate, so a
   stock on 0.5x normal volume can be BUY NOW. `setup_type` does not affect the
   score except when it is Failed.
2. **Failed breakouts earn proximity points.** Any price below the level counts as
   "near" it: full 8 proximity marks and a passed entry check.
3. **The loss-making penalty never fires.** Nothing sets `loss_making`.
4. **The stop ignores volatility.** 1.5% is the same for every stock although
   `atr_pct` is already computed.
5. **`vwap_dist_pct` is not a real VWAP distance.** On daily bars the library's
   VWAP equals the day's (high + low + close) / 3.
6. **Score Breakdown does not add up.** The sheet omits relative strength,
   confluence and the fundamentals bonus.
7. **No backtest.** Nothing in the repo shows the weights or bands predict returns.
