"""Emails the daily breakout scan report as an Excel attachment.

Reads credentials from environment variables (set as GitHub Actions secrets):
    GMAIL_ADDRESS       - the Gmail address to send from
    GMAIL_APP_PASSWORD  - a Gmail App Password (not your normal password)
    RECIPIENT_EMAIL     - who receives the email (defaults to GMAIL_ADDRESS)

Run:
    python send_email.py --pattern "data/output/*.xlsx"
"""

import argparse
import glob
import os
import smtplib
import ssl
from email.message import EmailMessage
from pathlib import Path


def find_latest_report(pattern):
    matches = sorted(glob.glob(pattern))
    return Path(matches[-1]) if matches else None


def _summary(attachment):
    """The report's 'Summary' sheet as {metric: text}; empty if it can't be read."""
    try:
        import pandas as pd
        df = pd.read_excel(attachment, sheet_name="Summary", dtype=str).fillna("")
    except Exception:
        return {}
    return dict(zip(df["Metric"], df["Value"]))


def _top_picks_text(attachment, summary):
    """Best-effort plain-text summary of the 'Top Picks' sheet for the email body."""
    try:
        import pandas as pd
        df = pd.read_excel(attachment, sheet_name="Top Picks")
    except Exception:
        return ""
    no_fundamentals = summary.get("Fundamentals") == "Unavailable"
    if df.empty:
        return "No stock was rated BUY in this scan."
    if no_fundamentals:
        lines = ["Company fundamentals could not be downloaded, so these BUY-rated "
                 "stocks are ranked on technicals only:", ""]
    else:
        lines = ["Top Picks (technical + fundamental):", ""]
    for _, r in df.head(10).iterrows():
        rank = r.get("true_rank", "-")
        line = (f"{rank}. {r.get('symbol', '')} [{r.get('action', '')}] "
                f"close={r.get('close', '-')} score={r.get('final_score', '-')}")
        if isinstance(r.get("checks_passed"), str):
            failed = r.get("checks_failed")
            line += (f" {r.get('sector')}, company checks passed: {r['checks_passed']}"
                     + (f" (failed: {failed})" if isinstance(failed, str) else ""))
        lines.append(line)
    return "\n".join(lines)


def _tested_picks_text(attachment, summary):
    """The picks from signals that were tested on 10 years, with the test's verdict."""
    try:
        import pandas as pd
        df = pd.read_excel(attachment, sheet_name="Tested Picks")
    except Exception:
        return ""
    lines = [f"TESTED DAY-TO-DAY PICKS: {summary.get('Tested picks', '')}", summary.get("Tested picks verdict", "")]
    if "Symbol" in df.columns:
        for name, group in df.groupby("Group", sort=False):
            lines += ["", f"{name}:"]
            for _, r in group.iterrows():
                checks = r.get("Company checks passed")
                lines.append(f"{r['Rank']}. {r['Symbol']} close={r['Close']}"
                             + (f", company checks passed: {checks}" if isinstance(checks, str) else ""))
    return "\n".join(lines) + "\n\n"


def _session_label():
    from datetime import datetime, timezone, timedelta
    ist = datetime.now(timezone(timedelta(hours=5, minutes=30)))
    if ist.hour < 9 or (ist.hour == 9 and ist.minute < 15):
        return "Pre-Market"
    if ist.hour < 15 or (ist.hour == 15 and ist.minute < 30):
        return "Mid-Session"
    return "Post-Close"


def build_message(sender, recipient, attachment):
    msg = EmailMessage()
    status = "report attached" if attachment and attachment.exists() else "no report generated"
    summary = _summary(attachment) if attachment and attachment.exists() else {}
    session = summary.get("Scan session") or _session_label()
    warning = summary.get("Price warning", "")
    coverage = summary.get("Coverage warning", "")
    flag = ("OLD PRICES - " if warning else "") + ("INCOMPLETE - " if coverage else "")
    msg["Subject"] = f"Breakout Scanner [{session}] - {flag}{status}"
    msg["From"] = sender
    msg["To"] = recipient

    if attachment and attachment.exists():
        top_text = _top_picks_text(attachment, summary)
        prices = f"WARNING: {warning}\n\n" if warning else (
            f"Prices as of {summary['Prices as of']}\n\n" if summary.get("Prices as of") else "")
        heading = ("BREAKOUT RATINGS: these had no edge when 61 past reports were checked, so treat them as "
                   "a watchlist.\n\n")
        if coverage:
            prices += f"WARNING: {coverage}\n\n"
        body = prices + _tested_picks_text(attachment, summary) + ((heading + top_text + "\n\n") if top_text else "") + (
            "Full details in the attached Excel report.\n\n"
            "Educational tool only. Not investment advice."
        )
        msg.set_content(body)
        msg.add_attachment(
            attachment.read_bytes(),
            maintype="application",
            subtype="vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            filename=attachment.name,
        )
    else:
        msg.set_content(
            "No report was generated today.\n\n"
            "Educational tool only. Not investment advice."
        )
    return msg


def main():
    parser = argparse.ArgumentParser(description="Email the breakout scan report")
    parser.add_argument("--pattern", default="data/output/*.xlsx",
                         help="glob pattern to locate the generated report")
    parser.add_argument("--print", action="store_true", help="show the email instead of sending it")
    args = parser.parse_args()

    if args.print:
        msg = build_message("", "", find_latest_report(args.pattern))
        print(msg["Subject"], msg.get_body().get_content(), sep="\n\n")
        return

    sender = os.environ["GMAIL_ADDRESS"]
    password = os.environ["GMAIL_APP_PASSWORD"]
    recipient = os.environ.get("RECIPIENT_EMAIL", sender)

    attachment = find_latest_report(args.pattern)
    msg = build_message(sender, recipient, attachment)

    # Without a context, starttls() accepts any certificate, so an impostor could take the
    # password. This one checks that the server really is Gmail.
    with smtplib.SMTP("smtp.gmail.com", 587, timeout=30) as server:
        server.starttls(context=ssl.create_default_context())
        server.login(sender, password)
        server.send_message(msg)

    print(f"Email sent to {recipient}")


if __name__ == "__main__":
    main()
