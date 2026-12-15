import asyncio
from agent.agent import run_agent


async def main():
    print("=" * 50)
    print("Stock Research Agent")
    print("=" * 50)

    ticker = input("Enter stock ticker (e.g. AAPL, TSLA, RELIANCE.NS): ").strip().upper()

    print(f"\nResearching {ticker}... please wait\n")

    await run_agent(ticker)


if __name__ == "__main__":
    asyncio.run(main())
    