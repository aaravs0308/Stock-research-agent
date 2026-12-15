import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent.display import show_dashboard

load_dotenv()

SERVER = Path(__file__).resolve().parent.parent / "mcp_server" / "server.py"


def clean(result):
    if isinstance(result, list):
        result = "\n".join(
            p.get("text", "") if isinstance(p, dict) else str(p) for p in result
        )
    result = str(result)
    return re.sub(r"<think>.*?</think>", "", result, flags=re.S).strip()


async def run_agent(ticker: str):
    server_params = StdioServerParameters(
        command=sys.executable,  # same Python (venv) that runs main.py
        args=[str(SERVER)]
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await load_mcp_tools(session)
            tool_map = {tool.name: tool for tool in tools}

            async def call(name, **kwargs):
                print(f"Running {name}...")
                return clean(await tool_map[name].ainvoke(kwargs))

            past_reports = await call("search_past_reports", ticker=ticker)
            stock_data = await call("get_stock_data", ticker=ticker)
            financials = await call("get_financials", ticker=ticker)
            print(await call("save_stock_data", ticker=ticker))
            historical = await call("get_historical_prices", ticker=ticker)
            prediction = await call("predict_price_linear", ticker=ticker)
            lstm = await call("predict_price_lstm", ticker=ticker)
            decline = await call("check_decline", ticker=ticker, lstm_prediction=lstm)
            news = await call("get_news", ticker=ticker)
            sentiment = await call("analyze_sentiment", headlines=news)

            report = await call(
                "generate_report",
                ticker=ticker,
                stock_data=stock_data,
                financials=financials,
                news=news,
                sentiment=sentiment,
                historical_data=historical,
                prediction=prediction,
                past_reports=past_reports,
                lstm_prediction=lstm,
                decline_check=decline
            )

            rec_match = re.search(r"FINAL RECOMMENDATION:\W*(BUY|HOLD|SELL)", report, re.I)
            recommendation = rec_match.group(1).upper() if rec_match else "HOLD"

            sent_match = re.search(r"bullish|bearish|neutral", sentiment, re.I)
            sentiment_label = sent_match.group(0).capitalize() if sent_match else "Neutral"

            print(await call(
                "save_report_to_chroma",
                ticker=ticker,
                report=report,
                recommendation=recommendation,
                sentiment=sentiment_label
            ))

            show_dashboard(ticker, stock_data, financials, prediction,
                           sentiment_label, recommendation, report, lstm, decline)