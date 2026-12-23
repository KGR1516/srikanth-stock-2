"""Top 30 stocks: 10 large, 10 mid and 10 small caps, picked by a rule tested on 10 years.

Run:
    python -m src.leaders           # write the report and print the list
    python -m src.leaders --email   # also email it
"""
from __future__ import annotations

import click
import pandas as pd

from config import settings
from src.data import nse_fetcher
from src.leaders import backtest, data, reasons, report
from src.utils import session
from src.utils.logger import log

MIN_COVERAGE = 0.8  # of index members; below this Yahoo has failed and a list would mislead


@click.command()
@click.option("--email", is_flag=True, help="Email the report as well.")
def main(email: bool) -> None:
    members = data.index_members()
    prices = data.price_history([*members.index, *data.listed_symbols()])
    close, volume = prices["Close"], prices["Volume"]
    found = members.index.isin(close.columns).mean()
    if found < MIN_COVERAGE:
        raise SystemExit(f"Prices found for only {found:.0%} of index stocks; no report written")

    log.info(f"Testing rules on {close.shape[1]} stocks and {len(close)} days")
    summary = backtest.summarise(backtest.split(backtest.run(close, volume), close.index))
    rule = backtest.choose_rule(summary)
    lead = (summary["extra"].xs((backtest.ALL, backtest.CHOOSE_ON), level=("group", "hold")) * 100).round(2)
    log.info(f"Lead over typical stocks, {backtest.CHOOSE_ON}, % points:\n{lead.unstack('half').to_string()}")

    held = [s for s in members.index if s in close.columns]
    perf = reasons.performance(close[held])
    industries = reasons.industry_strength(perf, members)
    picks = report.pick(close[held], volume[held], members, rule)
    table = report.describe(picks, perf, industries, nse_fetcher.fetch_fundamentals(perf.loc[picks.index, "price"]))

    as_of = f"{close.index[-1]:%Y-%m-%d}"
    note = session.stale_note(pd.DataFrame({"bar_date": [as_of]}), ready=session.SETTLED)
    winners = report.ten_year_winners(perf, members, table)
    path = report.write(settings.OUTPUT_DIR / f"top30_{as_of}.xlsx", table, summary, rule,
                        winners, industries, as_of, note)
    body = report.text(table, summary, rule, winners, as_of, note)
    print(body)
    log.info(f"Report written to {path}")
    if email:
        report.send(body, path, as_of)
        log.info("Report emailed")


if __name__ == "__main__":
    main()
