from mcp.server.fastmcp import FastMCP
import os
import yfinance as yf
import requests
from dotenv import load_dotenv
import psycopg2
from datetime import date, datetime
from pathlib import Path
import chromadb
import numpy as np
from sklearn.linear_model import LinearRegression

import forecast

load_dotenv()

PROJECT_DIR = Path(__file__).resolve().parent.parent


def get_db_connection():
    return psycopg2.connect(
        host="localhost",
        port=5432,
        database="stock_research",
        user="postgres",
        password="postgres"
    )


def get_chroma_collection():
    client = chromadb.PersistentClient(path=str(PROJECT_DIR / "chroma_data"))
    return client.get_or_create_collection(
        name="stock_reports",
        metadata={"hnsw:space": "cosine"}
    )


mcp = FastMCP("Stock Research Server")


@mcp.tool()
def get_stock_data(ticker: str) -> str:
    """Get current stock price and basic info for a given ticker symbol"""
    info = yf.Ticker(ticker).info
    return f"""
    Company: {info.get('longName', 'N/A')}
    Current Price: {info.get('currentPrice', 'N/A')}
    Previous Close: {info.get('previousClose', 'N/A')}
    Market Cap: {info.get('marketCap', 'N/A')}
    52 Week High: {info.get('fiftyTwoWeekHigh', 'N/A')}
    52 Week Low: {info.get('fiftyTwoWeekLow', 'N/A')}
    """


@mcp.tool()
def get_financials(ticker: str) -> str:
    """Get financial ratios and fundamentals for a given ticker symbol"""
    info = yf.Ticker(ticker).info
    return f"""
    PE Ratio: {info.get('trailingPE', 'N/A')}
    EPS: {info.get('trailingEps', 'N/A')}
    Revenue: {info.get('totalRevenue', 'N/A')}
    Profit Margin: {info.get('profitMargins', 'N/A')}
    Debt to Equity (%): {info.get('debtToEquity', 'N/A')}
    Return on Equity: {info.get('returnOnEquity', 'N/A')}
    """


@mcp.tool()
def get_news(ticker: str) -> str:
    """Get latest news headlines for a given ticker symbol"""
    api_key = os.getenv("NEWS_API_KEY")
    url = f"https://newsapi.org/v2/everything?q={ticker}&sortBy=publishedAt&pageSize=5&apiKey={api_key}"
    response = requests.get(url, timeout=15)
    if not response.ok:
        return f"News unavailable (NewsAPI error {response.status_code})"
    articles = response.json().get("articles", [])
    return "\n".join(a["title"] for a in articles if a.get("title"))


@mcp.tool()
def analyze_sentiment(headlines: str) -> str:
    """Analyze sentiment of news headlines as Bullish, Bearish or Neutral"""
    from langchain_groq import ChatGroq
    llm = ChatGroq(
        model="qwen/qwen3.8-27b",
        api_key=os.getenv("GROQ_API_KEY"),
        max_tokens=150,
        reasoning_effort="none"
    )
    response = llm.invoke(f"""
    Analyze the sentiment of these news headlines about a stock.
    Reply with one word (Bullish, Bearish or Neutral) followed by a one line reason.
    Headlines:
    {headlines}
    """)
    return response.content


@mcp.tool()
def generate_report(ticker: str, stock_data: str, financials: str, news: str,
                    sentiment: str, historical_data: str, prediction: str,
                    past_reports: str, lstm_prediction: str,
                    decline_check: str) -> str:
    """Generate a final research report combining all data"""
    from langchain_groq import ChatGroq
    llm = ChatGroq(
        model="qwen/qwen3.8-27b",
        api_key=os.getenv("GROQ_API_KEY"),
        max_tokens=1100,
        reasoning_effort="none"
    )
    response = llm.invoke(f"""
    Write a professional stock research report for {ticker}. Keep it under 450 words.

    Stock Data: {stock_data}
    Financials: {financials}
    Historical Trend: {historical_data}
    Linear Regression Prediction: {prediction}
    LSTM Prediction: {lstm_prediction}
    Decline Check: {decline_check}
    Recent News: {news}
    Sentiment: {sentiment}
    Past Reports: {past_reports}

    Include: Summary, ML prediction analysis, Decline Assessment, Key Strengths,
    Key Risks, and a target price.
    In the Decline Assessment, explain the Decline Check verdict and say whether the news
    gives a likely cause for any fall. If it does not, say the cause is unclear.
    If a model's reliability is low, do not base the recommendation on it.
    Use only the data given above and do not invent historical comparisons.
    End with one final line in exactly this format:
    FINAL RECOMMENDATION: BUY or HOLD or SELL
    """)
    return response.content


@mcp.tool()
def save_stock_data(ticker: str) -> str:
    """Fetch current stock data and save it to PostgreSQL"""
    try:
        info = yf.Ticker(ticker).info
        current_price = float(info.get("currentPrice") or 0)
        previous_close = float(info.get("previousClose") or 0)
        market_cap = int(info.get("marketCap") or 0)
        week_52_high = float(info.get("fiftyTwoWeekHigh") or 0)
        week_52_low = float(info.get("fiftyTwoWeekLow") or 0)
        pe_ratio = float(info.get("trailingPE") or 0)
        eps = float(info.get("trailingEps") or 0)
        revenue = int(info.get("totalRevenue") or 0)
        profit_margin = float(info.get("profitMargins") or 0)
        debt_to_equity = float(info.get("debtToEquity") or 0)
        return_on_equity = float(info.get("returnOnEquity") or 0)

        conn = get_db_connection()
        cur = conn.cursor()

        cur.execute(
            "INSERT INTO search_request (ticker) VALUES (%s) RETURNING request_id",
            (ticker,)
        )
        request_id = cur.fetchone()[0]

        price_change = round(current_price - previous_close, 2)
        price_change_pct = round((price_change / previous_close) * 100, 2) if previous_close else 0

        cur.execute("""
            INSERT INTO stock_price_history (
                request_id, ticker, trade_date, current_price, previous_close,
                market_cap, week_52_high, week_52_low, price_change, price_change_pct
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """, (request_id, ticker, date.today(), current_price, previous_close,
              market_cap, week_52_high, week_52_low, price_change, price_change_pct))

        cur.execute("""
            INSERT INTO financial_data (
                request_id, ticker, trade_date, pe_ratio, eps, revenue,
                profit_margin, debt_to_equity, return_on_equity
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """, (request_id, ticker, date.today(), pe_ratio, eps, revenue,
              profit_margin, debt_to_equity, return_on_equity))

        conn.commit()
        cur.close()
        conn.close()
        return f"Saved {ticker} to database. Request ID: {request_id}"

    except Exception as e:
        return f"Database error: {str(e)}"


@mcp.tool()
def get_historical_prices(ticker: str) -> str:
    """Fetch historical stock prices and calculate trends from PostgreSQL"""
    try:
        conn = get_db_connection()
        cur = conn.cursor()

        cur.execute("""
            SELECT trade_date, current_price, previous_close,
                   price_change, price_change_pct,
                   week_52_high, week_52_low, market_cap
            FROM stock_price_history
            WHERE ticker = %s
            ORDER BY fetched_at DESC
            LIMIT 5
        """, (ticker,))
        price_rows = cur.fetchall()

        cur.execute("""
            SELECT trade_date, pe_ratio, eps, revenue,
                   profit_margin, debt_to_equity, return_on_equity
            FROM financial_data
            WHERE ticker = %s
            ORDER BY recorded_at DESC
            LIMIT 5
        """, (ticker,))
        fin_rows = cur.fetchall()

        cur.close()
        conn.close()

        if not price_rows:
            return f"No historical data found for {ticker} yet. This is the first search."

        price_history = f"Historical Price Data for {ticker}:\n"
        for row in price_rows:
            price_history += f"""
Date: {row[0]} | Price: ${row[1]} | Prev Close: ${row[2]}
Change: ${row[3]} ({row[4]}%) | 52W High: ${row[5]} | 52W Low: ${row[6]}
"""

        if len(price_rows) >= 2:
            latest_price = float(price_rows[0][1])
            oldest_price = float(price_rows[-1][1])
            total_change = round(latest_price - oldest_price, 2)
            total_pct = round(((latest_price - oldest_price) / oldest_price) * 100, 2) if oldest_price else 0
            price_history += f"\nOverall Trend: ${total_change} ({total_pct}%) over last {len(price_rows)} records"

        fin_history = f"\nHistorical Financial Data for {ticker}:\n"
        for row in fin_rows:
            fin_history += f"""
Date: {row[0]} | PE: {row[1]} | EPS: {row[2]}
Revenue: ${row[3]} | Margin: {row[4]} | D/E: {row[5]} | ROE: {row[6]}
"""

        return price_history + fin_history

    except Exception as e:
        return f"Database error: {str(e)}"


@mcp.tool()
def predict_price_linear(ticker: str) -> str:
    """Predict future stock price using Linear Regression on historical data"""
    try:
        try:
            conn = get_db_connection()
            cur = conn.cursor()
            cur.execute("""
                SELECT trade_date, current_price
                FROM stock_price_history
                WHERE ticker = %s
                ORDER BY fetched_at ASC
            """, (ticker,))
            rows = cur.fetchall()
            cur.close()
            conn.close()
        except psycopg2.Error:
            rows = []  # database unavailable: use yfinance below

        if len(rows) < 10:
            hist = yf.Ticker(ticker).history(period="1mo")
            if hist.empty:
                return "Not enough data for Linear Regression prediction."
            prices = hist["Close"].values
            source = f"yfinance (last month, {len(prices)} trading days)"
        else:
            prices = np.array([float(r[1]) for r in rows])
            source = f"PostgreSQL ({len(prices)} records)"

        days = np.arange(1, len(prices) + 1)
        X = days.reshape(-1, 1)

        model = LinearRegression()
        model.fit(X, prices)

        slope = round(float(model.coef_[0]), 4)
        intercept = round(float(model.intercept_), 2)
        r2 = round(float(model.score(X, prices)), 4)

        pred_7 = round(float(model.predict([[len(days) + 7]])[0]), 2)
        pred_14 = round(float(model.predict([[len(days) + 14]])[0]), 2)
        current_price = float(prices[-1])

        pct_7 = round(((pred_7 - current_price) / current_price) * 100, 2)
        pct_14 = round(((pred_14 - current_price) / current_price) * 100, 2)
        trend = "Upward" if slope > 0 else "Downward"
        fit = "Strong fit" if r2 > 0.7 else "Weak fit, use with caution"

        return f"""
Linear Regression Price Prediction for {ticker}:
Data Source: {source}
Slope: ${slope} per day ({trend} trend)
Intercept: ${intercept}
R2 Score: {r2} ({fit})
Current Price: ${round(current_price, 2)}
7-Day Prediction: ${pred_7} ({pct_7}%)
14-Day Prediction: ${pred_14} ({pct_14}%)
Note: Linear Regression assumes the trend continues in a straight line.
"""

    except Exception as e:
        return f"Linear Regression error: {str(e)}"


@mcp.tool()
def predict_price_lstm(ticker: str) -> str:
    """Forecast the price 7 trading days ahead using an LSTM neural network"""
    try:
        return forecast.lstm_forecast(ticker, forecast.load_history(ticker))
    except Exception as e:
        return f"LSTM error: {str(e)}"


@mcp.tool()
def check_decline(ticker: str, lstm_prediction: str) -> str:
    """Judge whether a falling share price is a normal dip or a warning sign"""
    try:
        hist = forecast.load_history(ticker, "2y")
        index = {"NS": "^NSEI", "BO": "^BSESN"}.get(ticker.upper().split(".")[-1])
        if index is None and "." not in ticker:
            index = "^GSPC"
        try:
            market = forecast.load_history(index, "3mo") if index else None
        except Exception:
            market = None
        return forecast.judge_decline(ticker, hist, market, lstm_prediction)
    except Exception as e:
        return f"Decline check error: {str(e)}"


@mcp.tool()
def save_report_to_chroma(ticker: str, report: str, recommendation: str, sentiment: str) -> str:
    """Save a generated research report to ChromaDB vector database"""
    try:
        collection = get_chroma_collection()
        now = datetime.now()
        report_id = f"report_{ticker}_{now.strftime('%Y%m%d_%H%M%S')}"

        collection.add(
            documents=[report],
            metadatas=[{
                "ticker": ticker,
                "recommendation": recommendation,
                "sentiment": sentiment,
                "date": now.strftime("%Y-%m-%d"),
                "timestamp": now.strftime("%Y-%m-%d %H:%M:%S")
            }],
            ids=[report_id]
        )
        return f"Report saved to ChromaDB with ID: {report_id}"

    except Exception as e:
        return f"ChromaDB error: {str(e)}"


@mcp.tool()
def search_past_reports(ticker: str) -> str:
    """Search ChromaDB for past research reports on a given ticker"""
    try:
        collection = get_chroma_collection()
        results = collection.query(
            query_texts=[f"{ticker} stock research analysis recommendation"],
            n_results=3,
            where={"ticker": ticker}
        )

        if not results["documents"][0]:
            return f"No past reports found for {ticker}. This is the first analysis."

        past = f"Past Research Reports for {ticker}:\n" + "=" * 50 + "\n"
        for i, (doc, meta) in enumerate(zip(results["documents"][0], results["metadatas"][0])):
            past += f"""
Report {i + 1}:
Date: {meta.get('date', 'N/A')}
Sentiment: {meta.get('sentiment', 'N/A')}
Recommendation: {meta.get('recommendation', 'N/A')}
Summary: {doc[:300]}...
{'-' * 40}
"""
        return past

    except Exception as e:
        return f"ChromaDB error: {str(e)}"


if __name__ == "__main__":
    mcp.run()