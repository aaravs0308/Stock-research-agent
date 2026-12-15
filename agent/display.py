"""Formats the research results as a colour dashboard in the terminal."""
import re

from rich import box
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

console = Console()


def fields(text):
    """Turn 'Name: value' lines into a dictionary."""
    pairs = (line.split(":", 1) for line in text.splitlines() if ":" in line)
    return {name.strip(): value.strip() for name, value in pairs}


def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def money(value, symbol):
    if value is None:
        return "N/A"
    sign, value = "-" if value < 0 else "", abs(value)
    for size, letter in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
        if value >= size:
            return f"{sign}{symbol}{value / size:,.2f}{letter}"
    return f"{sign}{symbol}{value:,.2f}"


def percent(value):
    return "N/A" if value is None else f"{value * 100:.2f}%"


def show_decline(text):
    d = fields(text)
    verdict = d.get("Verdict")
    if verdict is None:
        console.print(Panel(text, title="DECLINE CHECK"))
        return
    colour = {"SERIOUS DECLINE": "red", "CAUTION": "yellow",
              "NORMAL DIP": "cyan"}.get(verdict, "green")
    lines = f"[bold {colour}]{verdict}[/]\n\n"
    lines += "   ".join(f"{name}: [bold]{d.get(name, 'N/A')}[/]"
                        for name in ("1 Day", "5 Days", "20 Days", "From 52-Week High"))
    for line in text.splitlines():
        if line.startswith("Signal: "):
            lines += f"\n• {line[8:]}"
    console.print(Panel(lines, title="DECLINE CHECK", border_style=colour))


def show_lstm(text, symbol):
    p = fields(text)
    if "7-Day Price" not in p:
        console.print(Panel(text, title="LSTM PREDICTION"))
        return
    lines = (f"7 days: [bold]{symbol}{p['7-Day Price']} ({p['7-Day Change']})[/]\n"
             f"Direction accuracy in test: {p['Test Direction Accuracy']}\n"
             f"Average error in test: {p['Test Average Error']}\n")
    colour = "red" if p["Reliability"].startswith("Low") else "yellow"
    lines += f"[bold {colour}]Reliability: {p['Reliability']}[/]"
    console.print(Panel(lines, title="LSTM PREDICTION"))


def show_dashboard(ticker, stock_data, financials, prediction, sentiment, recommendation, report,
                   lstm, decline):
    s, f = fields(stock_data), fields(financials)

    if ticker.upper().endswith((".NS", ".BO")):
        symbol = "₹"
    else:
        symbol = "" if "." in ticker else "$"

    price = number(s.get("Current Price"))
    previous = number(s.get("Previous Close"))
    high = number(s.get("52 Week High"))
    low = number(s.get("52 Week Low"))
    # Yahoo reports debt-to-equity as a percentage (84.28 means 0.84)
    debt = number(f.get("Debt to Equity (%)", f.get("Debt to Equity")))

    # 1. Headline: company, price, today's change and recommendation
    headline = f"[bold white]{s.get('Company', ticker)} ({ticker.upper()})[/]\n\n"
    headline += f"[bold]{money(price, symbol)}[/]"
    if price is not None and previous:
        change = price - previous
        colour, arrow = ("green", "▲") if change >= 0 else ("red", "▼")
        headline += f"   [bold {colour}]{arrow} {change:+.2f} ({change / previous * 100:+.2f}%)[/]"
    badge = {"BUY": "green", "HOLD": "yellow", "SELL": "red"}[recommendation]
    headline += f"\n\n[bold white on {badge}]  {recommendation}  [/]   Sentiment: [bold]{sentiment}[/]"
    console.print()
    console.print(Panel(headline, border_style=badge, box=box.DOUBLE))

    show_decline(decline)

    # 2. Key financial stats
    table = Table(title="KEY FINANCIAL STATS", box=box.ROUNDED, title_style="bold cyan", show_lines=True)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="bold")
    table.add_row("Market Cap", money(number(s.get("Market Cap")), symbol))
    table.add_row("Revenue", money(number(f.get("Revenue")), symbol))
    table.add_row("Profit Margin", percent(number(f.get("Profit Margin"))))
    table.add_row("Return on Equity", percent(number(f.get("Return on Equity"))))
    pe = number(f.get("PE Ratio"))
    table.add_row("P/E Ratio", "N/A" if pe is None else f"{pe:.2f}")
    table.add_row("EPS", money(number(f.get("EPS")), symbol))
    table.add_row("Debt to Equity", "N/A" if debt is None else f"{debt / 100:.2f}x")
    console.print(table)

    # 3. Where the price sits in its 52-week range
    if price is not None and high is not None and low is not None and high > low:
        position = max(0.0, min(1.0, (price - low) / (high - low)))
        dot = round(position * 30)
        bar = "─" * dot + "[bold yellow]●[/]" + "─" * (30 - dot)
        console.print(Panel(
            f"{money(low, symbol)}  {bar}  {money(high, symbol)}\n"
            f"Price is [bold]{position * 100:.0f}%[/] of the way from the 52-week low to the high",
            title="52-WEEK RANGE"))

    # 4. Price prediction, with a warning when the model fits poorly
    p = fields(prediction)
    if "7-Day Prediction" in p:
        r2 = re.match(r"-?[\d.]+", p.get("R2 Score", ""))
        lines = (f"7 days:  [bold]{p['7-Day Prediction']}[/]\n"
                 f"14 days: [bold]{p['14-Day Prediction']}[/]\n"
                 f"R² score: {p.get('R2 Score', 'N/A')}")
        if r2 and float(r2.group()) <= 0.7:
            lines += "\n[bold red]Low reliability: do not rely on these figures[/]"
        console.print(Panel(lines, title="LINEAR REGRESSION PREDICTION"))

    show_lstm(lstm, symbol)

    # 5. The written report
    console.print(Panel(Markdown(report), title="RESEARCH REPORT", border_style="cyan"))