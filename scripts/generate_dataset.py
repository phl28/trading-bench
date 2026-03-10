#!/usr/bin/env python3
"""Generate benchmark dataset questions using real market data from yfinance."""

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import yfinance as yf
import pandas as pd

DATASETS_DIR = Path(__file__).parent.parent / "src" / "trading_bench" / "datasets"

TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "JPM", "V", "JNJ",
           "WMT", "PG", "UNH", "HD", "MA"]

END_DATE = datetime(2025, 1, 1)
START_DATE = END_DATE - timedelta(days=365)


def format_ohlcv(df: pd.DataFrame, days: int = 60) -> str:
    recent = df.tail(days)
    lines = ["Date,Open,High,Low,Close,Volume"]
    for idx, row in recent.iterrows():
        date_str = idx.strftime("%Y-%m-%d") if hasattr(idx, "strftime") else str(idx)
        lines.append(f"{date_str},{row['Open']:.2f},{row['High']:.2f},{row['Low']:.2f},{row['Close']:.2f},{int(row['Volume'])}")
    return "\n".join(lines)


def get_direction(df: pd.DataFrame, forward_days: int = 20) -> tuple[str, float]:
    if len(df) < forward_days + 1:
        return "neutral", 0.0
    start_price = df["Close"].iloc[-(forward_days + 1)]
    end_price = df["Close"].iloc[-1]
    ret = (end_price - start_price) / start_price
    direction = "up" if ret > 0.02 else ("down" if ret < -0.02 else "neutral")
    return direction, float(ret)


def generate_technical_analysis(tickers: list[str]) -> list[dict]:
    questions = []
    for i, ticker in enumerate(tickers[:12]):
        try:
            stock = yf.Ticker(ticker)
            df = stock.history(start=START_DATE, end=END_DATE)
            if df.empty or len(df) < 60:
                continue

            ohlcv = format_ohlcv(df, 60)
            direction, ret = get_direction(df)

            questions.append({
                "id": f"ta_{i+1:03d}",
                "category": "technical_analysis",
                "difficulty": ["easy", "medium", "hard"][i % 3],
                "question": f"Analyze the following 60-day price history for {ticker}. Identify the current trend, key support and resistance levels, and any notable chart patterns. What is your outlook for the next 2-4 weeks?",
                "context": ohlcv,
                "expected_answer": None,
                "rubric": [
                    {"criterion": "trend_identification", "weight": 0.25},
                    {"criterion": "support_resistance_levels", "weight": 0.25},
                    {"criterion": "pattern_recognition", "weight": 0.25},
                    {"criterion": "actionable_outlook", "weight": 0.25},
                ],
                "eval_method": "llm_judge",
                "metadata": {
                    "ticker": ticker,
                    "date_range": f"{START_DATE.date()}/{END_DATE.date()}",
                    "data_source": "yfinance",
                    "actual_direction": direction,
                    "actual_return": round(ret, 4),
                },
            })
        except Exception as e:
            print(f"  Skipping {ticker}: {e}", file=sys.stderr)
    return questions


def generate_fundamental_analysis(tickers: list[str]) -> list[dict]:
    questions = []
    templates = [
        ("Calculate the P/E ratio, P/B ratio, and dividend yield for {ticker} based on the following financial data. Is the stock overvalued, fairly valued, or undervalued compared to the sector average P/E of 22?",
         [{"criterion": "calculation_accuracy", "weight": 0.4}, {"criterion": "valuation_assessment", "weight": 0.3}, {"criterion": "sector_comparison", "weight": 0.3}]),
        ("Analyze {ticker}'s revenue growth, profit margins, and return on equity from the financial data below. What does this suggest about the company's competitive position?",
         [{"criterion": "metric_calculation", "weight": 0.3}, {"criterion": "trend_analysis", "weight": 0.3}, {"criterion": "competitive_assessment", "weight": 0.4}]),
        ("Based on the balance sheet data for {ticker}, calculate the debt-to-equity ratio, current ratio, and interest coverage ratio. Assess the company's financial health.",
         [{"criterion": "ratio_calculations", "weight": 0.4}, {"criterion": "health_assessment", "weight": 0.3}, {"criterion": "risk_identification", "weight": 0.3}]),
    ]

    for i, ticker in enumerate(tickers[:12]):
        try:
            stock = yf.Ticker(ticker)
            info = stock.info or {}
            income = stock.income_stmt
            balance = stock.balance_sheet

            context_parts = [f"Company: {ticker} — {info.get('longName', ticker)}"]

            if income is not None and not income.empty:
                latest = income.iloc[:, 0]
                metrics = {
                    "Revenue": latest.get("Total Revenue"),
                    "Net Income": latest.get("Net Income"),
                    "Gross Profit": latest.get("Gross Profit"),
                    "Operating Income": latest.get("Operating Income"),
                    "EBITDA": latest.get("EBITDA"),
                }
                context_parts.append("\nIncome Statement (Latest FY):")
                for k, v in metrics.items():
                    if v is not None:
                        context_parts.append(f"  {k}: ${v:,.0f}")

            if balance is not None and not balance.empty:
                latest_bs = balance.iloc[:, 0]
                bs_metrics = {
                    "Total Assets": latest_bs.get("Total Assets"),
                    "Total Liabilities": latest_bs.get("Total Liabilities Net Minority Interest"),
                    "Stockholders Equity": latest_bs.get("Stockholders Equity"),
                    "Total Debt": latest_bs.get("Total Debt"),
                    "Cash": latest_bs.get("Cash And Cash Equivalents"),
                }
                context_parts.append("\nBalance Sheet (Latest):")
                for k, v in bs_metrics.items():
                    if v is not None:
                        context_parts.append(f"  {k}: ${v:,.0f}")

            key_stats = {
                "Market Cap": info.get("marketCap"),
                "Shares Outstanding": info.get("sharesOutstanding"),
                "Trailing P/E": info.get("trailingPE"),
                "Forward P/E": info.get("forwardPE"),
                "Price/Book": info.get("priceToBook"),
                "Dividend Yield": info.get("dividendYield"),
                "52-Week High": info.get("fiftyTwoWeekHigh"),
                "52-Week Low": info.get("fiftyTwoWeekLow"),
            }
            context_parts.append("\nKey Statistics:")
            for k, v in key_stats.items():
                if v is not None:
                    if isinstance(v, float) and v < 1:
                        context_parts.append(f"  {k}: {v:.2%}")
                    elif isinstance(v, (int, float)) and v > 1_000_000:
                        context_parts.append(f"  {k}: ${v:,.0f}")
                    else:
                        context_parts.append(f"  {k}: {v}")

            context = "\n".join(context_parts)
            template_idx = i % len(templates)
            q_text, rubric = templates[template_idx]

            pe = info.get("trailingPE")
            expected = None
            if template_idx == 0 and pe:
                valuation = "overvalued" if pe > 22 else ("undervalued" if pe < 22 else "fairly valued")
                expected = f"P/E: {pe:.1f}. The stock appears {valuation} relative to sector average P/E of 22."

            questions.append({
                "id": f"fa_{i+1:03d}",
                "category": "fundamental_analysis",
                "difficulty": ["easy", "medium", "hard"][i % 3],
                "question": q_text.format(ticker=ticker),
                "context": context,
                "expected_answer": expected,
                "rubric": rubric,
                "eval_method": "ground_truth" if expected else "llm_judge",
                "metadata": {
                    "ticker": ticker,
                    "data_source": "yfinance",
                },
            })
        except Exception as e:
            print(f"  Skipping {ticker}: {e}", file=sys.stderr)
    return questions


def generate_news_sentiment() -> list[dict]:
    scenarios = [
        {
            "headline": "Federal Reserve raises interest rates by 50 basis points, signals more hikes ahead",
            "article": "The Federal Reserve raised its benchmark interest rate by 50 basis points on Wednesday, bringing the federal funds rate to a range of 5.25%-5.75%. Chair Jerome Powell indicated that additional rate hikes may be necessary to bring inflation back to the 2% target. The decision was unanimous among voting FOMC members. Bond yields surged following the announcement, with the 10-year Treasury yield reaching 4.8%.",
            "expected_sentiment": "bearish",
            "affected": ["SPY", "QQQ", "TLT", "XLF"],
        },
        {
            "headline": "Apple reports record quarterly revenue of $130 billion, beating estimates by 8%",
            "article": "Apple Inc. reported fiscal Q1 revenue of $130 billion, surpassing analyst estimates of $120.4 billion. iPhone revenue grew 12% year-over-year to $75 billion, driven by strong demand for iPhone 16 Pro models. Services revenue reached $25 billion, a new record. CEO Tim Cook highlighted growth in emerging markets, particularly India, where revenue doubled. The company announced a $100 billion share buyback program.",
            "expected_sentiment": "bullish",
            "affected": ["AAPL", "SWKS", "QRVO", "AVGO"],
        },
        {
            "headline": "Major cybersecurity breach at largest US bank exposes 80 million customer records",
            "article": "JPMorgan Chase disclosed a massive cybersecurity breach that exposed personal and financial data of approximately 80 million customers. The breach, discovered during a routine security audit, had been ongoing for approximately three months. The bank stated that no unauthorized transactions have been detected but is offering free credit monitoring to affected customers. The SEC and FBI have opened investigations. Cybersecurity stocks surged on the news.",
            "expected_sentiment": "mixed",
            "affected": ["JPM", "CRWD", "PANW", "ZS"],
        },
        {
            "headline": "OPEC+ agrees to cut oil production by 2 million barrels per day",
            "article": "OPEC+ members agreed to cut oil production by 2 million barrels per day starting next month, the largest reduction since the pandemic. The decision was driven by concerns over weakening global demand and a desire to stabilize prices above $80 per barrel. The cuts represent roughly 2% of global supply. Analysts expect the move to push crude oil prices above $90 per barrel within weeks.",
            "expected_sentiment": "bullish for oil, bearish for consumers",
            "affected": ["XOM", "CVX", "COP", "XLE"],
        },
        {
            "headline": "FDA approves breakthrough Alzheimer's drug with 35% cognitive decline reduction",
            "article": "The FDA has granted full approval to NovaCure's Alzheimer's treatment, Cognitex, after Phase 3 trials showed a 35% reduction in cognitive decline compared to placebo. The drug targets amyloid plaques and tau tangles simultaneously, a first in Alzheimer's treatment. Analysts estimate the drug could generate $15 billion in annual peak sales. The approval process was expedited following strong trial data.",
            "expected_sentiment": "bullish",
            "affected": ["LLY", "BIIB", "ABBV"],
        },
        {
            "headline": "US-China trade tensions escalate as new tariffs imposed on $200B in tech imports",
            "article": "The US government announced new tariffs of 25% on $200 billion worth of Chinese technology imports, including semiconductors, consumer electronics, and EV batteries. China retaliated by imposing restrictions on rare earth mineral exports critical to US defense and technology sectors. Markets tumbled on the news, with the Nasdaq falling 3.2% in early trading. Supply chain disruptions are expected across the semiconductor industry.",
            "expected_sentiment": "bearish",
            "affected": ["NVDA", "AMD", "INTC", "TSM", "AAPL"],
        },
        {
            "headline": "Tesla announces major autonomous driving milestone, removes steering wheel option",
            "article": "Tesla announced that its Full Self-Driving system has achieved Level 4 autonomy certification from NHTSA, making it the first consumer vehicle approved for fully autonomous operation without driver supervision. The company will offer a 'no steering wheel' option on the Model 3 starting next quarter. Robotaxi service launch is planned for 10 major US cities by year-end. Traditional automakers' shares declined on the announcement.",
            "expected_sentiment": "bullish for Tesla, bearish for traditional auto",
            "affected": ["TSLA", "UBER", "LYFT", "F", "GM"],
        },
        {
            "headline": "Microsoft cloud revenue growth slows to 18%, missing expectations of 22%",
            "article": "Microsoft reported Azure cloud revenue growth of 18% year-over-year in Q3, below consensus estimates of 22%. The slowdown was attributed to enterprise customers optimizing their cloud spending and increasing competition from AWS and Google Cloud. Overall revenue of $62 billion was in line with expectations. CEO Satya Nadella emphasized AI integration as a growth driver for the coming fiscal year.",
            "expected_sentiment": "bearish",
            "affected": ["MSFT", "AMZN", "GOOGL"],
        },
        {
            "headline": "Breakthrough in solid-state battery technology promises 1000-mile EV range",
            "article": "QuantumPower Labs announced a breakthrough in solid-state battery technology achieving 800 Wh/kg energy density, nearly 4x current lithium-ion batteries. The technology promises 1000-mile range for electric vehicles with 10-minute charging times. The company signed a manufacturing partnership with Samsung SDI for mass production by 2027. Traditional lithium-ion battery makers saw shares decline on the news.",
            "expected_sentiment": "mixed",
            "affected": ["TSLA", "RIVN", "QS", "PANASONIC"],
        },
        {
            "headline": "Major US bank unexpectedly raises loan loss provisions by 40%, citing commercial real estate concerns",
            "article": "Wells Fargo announced a surprise 40% increase in loan loss provisions to $3.2 billion, citing deteriorating conditions in the commercial real estate sector. The bank revealed that delinquency rates on office building loans have risen to 8.5%, up from 4.2% a year ago. Management warned that CRE losses could persist through 2026. The announcement triggered a broader selloff in regional bank stocks.",
            "expected_sentiment": "bearish",
            "affected": ["WFC", "KRE", "XLF", "SPG"],
        },
    ]

    questions = []
    for i, s in enumerate(scenarios):
        questions.append({
            "id": f"ns_{i+1:03d}",
            "category": "news_sentiment",
            "difficulty": ["easy", "medium", "hard"][i % 3],
            "question": "Analyze the following financial news. Determine: (1) overall market sentiment, (2) specifically affected securities and expected direction for each, (3) estimated magnitude of price impact (minor <2%, moderate 2-5%, significant >5%), and (4) time horizon of the impact (intraday, short-term 1-5 days, medium-term 1-4 weeks).",
            "context": f"Headline: {s['headline']}\n\n{s['article']}",
            "expected_answer": None,
            "rubric": [
                {"criterion": "sentiment_classification", "weight": 0.25},
                {"criterion": "affected_securities_identification", "weight": 0.25},
                {"criterion": "magnitude_assessment", "weight": 0.25},
                {"criterion": "time_horizon_analysis", "weight": 0.25},
            ],
            "eval_method": "llm_judge",
            "metadata": {
                "data_source": "synthetic",
            },
        })
    return questions


def generate_financial_reasoning() -> list[dict]:
    problems = [
        {
            "question": "A company has revenue of $500M, COGS of $200M, operating expenses of $150M, interest expense of $20M, and a tax rate of 25%. Calculate: (1) Gross profit and gross margin, (2) Operating income and operating margin, (3) Net income and net margin.",
            "answer": "Gross Profit: $300M (60% margin). Operating Income: $150M (30% margin). Pre-tax Income: $130M. Net Income: $97.5M (19.5% margin).",
            "difficulty": "easy",
        },
        {
            "question": "An investor buys 100 shares of Stock A at $50 and sells a covered call with a strike price of $55 for a premium of $3 per share. If the stock is at $58 at expiration, what is the total profit/loss? What if the stock is at $48 at expiration?",
            "answer": "At $58: Stock called away at $55, gain = ($55-$50)*100 + $3*100 = $500 + $300 = $800. At $48: Stock loss = ($48-$50)*100 = -$200, premium received = $300. Net profit = $100.",
            "difficulty": "medium",
        },
        {
            "question": "Company X has FCF of $200M, expected to grow at 15% for 3 years, then 3% perpetually. WACC is 10%. Calculate the intrinsic value using a two-stage DCF model.",
            "answer": "Year 1 FCF: $230M, Year 2: $264.5M, Year 3: $304.18M. Terminal Value at end of Year 3: $304.18M * 1.03 / (0.10 - 0.03) = $4,447.2M. PV of FCFs: $230/1.1 + $264.5/1.21 + $304.18/1.331 = $209.09 + $218.60 + $228.53 = $656.22M. PV of Terminal Value: $4,447.2/1.331 = $3,341.24M. Intrinsic Value: $3,997.46M.",
            "difficulty": "hard",
        },
        {
            "question": "A bond has a face value of $1,000, a coupon rate of 6% (paid semi-annually), and 5 years to maturity. If the current market yield is 8%, what is the bond's price?",
            "answer": "Semi-annual coupon = $30. Semi-annual yield = 4%. Number of periods = 10. Price = 30 * [(1-(1.04)^-10)/0.04] + 1000/(1.04)^10 = 30 * 8.1109 + 1000 * 0.6756 = $243.33 + $675.56 = $918.89.",
            "difficulty": "medium",
        },
        {
            "question": "A portfolio consists of: Stock A (40% weight, beta 1.2, expected return 12%), Stock B (35% weight, beta 0.8, expected return 9%), Stock C (25% weight, beta 1.5, expected return 14%). Risk-free rate is 3%. Calculate: (1) Portfolio beta, (2) Portfolio expected return, (3) Is each stock fairly priced according to CAPM if market expected return is 10%?",
            "answer": "Portfolio beta: 0.4*1.2 + 0.35*0.8 + 0.25*1.5 = 0.48 + 0.28 + 0.375 = 1.135. Portfolio expected return: 0.4*12% + 0.35*9% + 0.25*14% = 4.8% + 3.15% + 3.5% = 11.45%. CAPM expected returns: A = 3% + 1.2*(10%-3%) = 11.4% (actual 12% → undervalued), B = 3% + 0.8*7% = 8.6% (actual 9% → undervalued), C = 3% + 1.5*7% = 13.5% (actual 14% → undervalued).",
            "difficulty": "hard",
        },
        {
            "question": "A company's current share price is $80. It pays an annual dividend of $4, which is expected to grow at 5% per year. Using the Gordon Growth Model, calculate: (1) the implied cost of equity, (2) if the required return is 10%, what should the fair value be?",
            "answer": "Implied cost of equity: r = (D1/P0) + g = ($4*1.05/$80) + 0.05 = 0.0525 + 0.05 = 10.25%. Fair value at 10% required return: P = D1/(r-g) = $4.20/(0.10-0.05) = $4.20/0.05 = $84.00.",
            "difficulty": "easy",
        },
        {
            "question": "An options trader sells 10 put contracts (each for 100 shares) on Stock XYZ at a strike price of $45 with a premium of $2.50 per share. The margin requirement is 20% of the underlying value plus the premium received. Calculate: (1) Total premium received, (2) Maximum loss, (3) Breakeven price, (4) Initial margin requirement.",
            "answer": "Total premium: 10 * 100 * $2.50 = $2,500. Maximum loss: (45 - 0) * 1000 - $2,500 = $42,500. Breakeven: $45 - $2.50 = $42.50. Margin: 0.20 * $45 * 1000 + $2,500 = $9,000 + $2,500 = $11,500.",
            "difficulty": "medium",
        },
        {
            "question": "Company ABC has the following capital structure: Debt of $400M at 6% interest rate, Preferred stock of $100M at 8% dividend rate, Common equity of $500M with a cost of equity of 12%. The corporate tax rate is 30%. Calculate the WACC.",
            "answer": "Total capital: $1,000M. Weights: Debt=40%, Preferred=10%, Equity=50%. After-tax cost of debt: 6% * (1-0.30) = 4.2%. WACC = 0.40*4.2% + 0.10*8% + 0.50*12% = 1.68% + 0.80% + 6.00% = 8.48%.",
            "difficulty": "easy",
        },
        {
            "question": "A convertible bond has a face value of $1,000, a conversion ratio of 20 shares, and currently trades at $1,150. The underlying stock trades at $52. Calculate: (1) Conversion value, (2) Conversion premium, (3) Conversion premium as a percentage, (4) If the stock rises to $65, what is the minimum bond value?",
            "answer": "Conversion value: 20 * $52 = $1,040. Conversion premium: $1,150 - $1,040 = $110. Premium %: $110/$1,040 = 10.58%. At $65: Conversion value = 20 * $65 = $1,300 (minimum bond value, as bond must be worth at least its conversion value).",
            "difficulty": "medium",
        },
        {
            "question": "An investor uses a dollar-cost averaging strategy, investing $1,000 monthly into an ETF. Over 4 months, the ETF price was: Month 1: $50, Month 2: $40, Month 3: $45, Month 4: $55. Calculate: (1) Total shares purchased, (2) Average cost per share, (3) If the investor had invested $4,000 lump sum in Month 1, compare the two strategies' returns.",
            "answer": "Shares: M1=20, M2=25, M3=22.22, M4=18.18. Total=85.40 shares. Average cost: $4,000/85.40 = $46.84/share. DCA portfolio value at $55: 85.40 * $55 = $4,697. DCA return: 17.4%. Lump sum: 80 shares * $55 = $4,400. Lump sum return: 10%. DCA outperformed by 7.4%.",
            "difficulty": "medium",
        },
    ]

    questions = []
    for i, p in enumerate(problems):
        questions.append({
            "id": f"fr_{i+1:03d}",
            "category": "financial_reasoning",
            "difficulty": p["difficulty"],
            "question": p["question"],
            "context": "",
            "expected_answer": p["answer"],
            "rubric": [],
            "eval_method": "ground_truth",
            "metadata": {"data_source": "curated"},
        })
    return questions


def generate_stock_screening() -> list[dict]:
    scenarios = [
        {
            "question": "From the following list of stocks with their key metrics, identify all stocks that meet these criteria: P/E ratio below 20, dividend yield above 2%, and market cap above $100B. Rank them by dividend yield (highest first) and explain your reasoning for each selection.",
            "difficulty": "easy",
        },
        {
            "question": "Screen the following stocks for a value investing strategy: P/E below sector average, P/B below 3, positive free cash flow, debt-to-equity below 1.5, and consistent dividend growth over the past 3 years. Identify qualifying stocks and rank by overall value score.",
            "difficulty": "medium",
        },
        {
            "question": "Screen for growth stocks with the following criteria: Revenue growth >15% YoY, earnings growth >20% YoY, ROE >15%, and operating margin improvement. From the qualifying stocks, identify which ones also have reasonable valuations (PEG ratio <2).",
            "difficulty": "medium",
        },
        {
            "question": "Identify stocks from the provided data that show signs of potential mean reversion: trading >20% below 52-week high, RSI below 30, but with strong fundamentals (positive FCF, low debt-to-equity, stable/growing revenue). Rank by mean reversion potential.",
            "difficulty": "hard",
        },
    ]

    questions = []
    for i, s in enumerate(scenarios):
        try:
            tickers_subset = TICKERS[:10]
            data_lines = ["Ticker,Price,MarketCap(B),P/E,P/B,DivYield(%),DebtToEquity,ROE(%),RevenueGrowth(%),EarningsGrowth(%),FCF(B),52WkHigh,RSI"]

            for ticker in tickers_subset:
                stock = yf.Ticker(ticker)
                info = stock.info or {}
                price = info.get("currentPrice") or info.get("previousClose", 0)
                mcap = (info.get("marketCap", 0) or 0) / 1e9
                pe = info.get("trailingPE", 0) or 0
                pb = info.get("priceToBook", 0) or 0
                div_yield = (info.get("dividendYield", 0) or 0) * 100
                de = info.get("debtToEquity", 0) or 0
                roe = (info.get("returnOnEquity", 0) or 0) * 100
                rev_growth = (info.get("revenueGrowth", 0) or 0) * 100
                earn_growth = (info.get("earningsGrowth", 0) or 0) * 100
                fcf = (info.get("freeCashflow", 0) or 0) / 1e9
                high52 = info.get("fiftyTwoWeekHigh", 0) or 0

                data_lines.append(f"{ticker},{price:.2f},{mcap:.1f},{pe:.1f},{pb:.2f},{div_yield:.2f},{de:.2f},{roe:.1f},{rev_growth:.1f},{earn_growth:.1f},{fcf:.1f},{high52:.2f},50")

            context = "\n".join(data_lines)

            expected = None
            if i == 0:
                qualifying = []
                for ticker in tickers_subset:
                    stock = yf.Ticker(ticker)
                    info = stock.info or {}
                    pe = info.get("trailingPE") or 999
                    div_yield = (info.get("dividendYield") or 0) * 100
                    mcap = (info.get("marketCap") or 0) / 1e9
                    if pe < 20 and div_yield > 2 and mcap > 100:
                        qualifying.append(f"{ticker} (P/E: {pe:.1f}, Div: {div_yield:.1f}%)")
                if qualifying:
                    expected = "Qualifying stocks: " + ", ".join(qualifying)

            questions.append({
                "id": f"ss_{i+1:03d}",
                "category": "stock_screening",
                "difficulty": s["difficulty"],
                "question": s["question"],
                "context": context,
                "expected_answer": expected,
                "rubric": [
                    {"criterion": "correct_stock_selection", "weight": 0.3},
                    {"criterion": "ranking_quality", "weight": 0.3},
                    {"criterion": "justification_quality", "weight": 0.4},
                ],
                "eval_method": "ground_truth" if expected else "llm_judge",
                "metadata": {"data_source": "yfinance"},
            })
        except Exception as e:
            print(f"  Error generating screening Q{i+1}: {e}", file=sys.stderr)
    return questions


def write_jsonl(path: Path, records: list[dict]):
    with open(path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    print(f"  Wrote {len(records)} questions to {path.name}")


def main():
    print("Generating Technical Analysis questions...")
    ta = generate_technical_analysis(TICKERS)
    write_jsonl(DATASETS_DIR / "technical_analysis.jsonl", ta)

    print("Generating Fundamental Analysis questions...")
    fa = generate_fundamental_analysis(TICKERS)
    write_jsonl(DATASETS_DIR / "fundamental_analysis.jsonl", fa)

    print("Generating News Sentiment questions...")
    ns = generate_news_sentiment()
    write_jsonl(DATASETS_DIR / "news_sentiment.jsonl", ns)

    print("Generating Financial Reasoning questions...")
    fr = generate_financial_reasoning()
    write_jsonl(DATASETS_DIR / "financial_reasoning.jsonl", fr)

    print("Generating Stock Screening questions...")
    ss = generate_stock_screening()
    write_jsonl(DATASETS_DIR / "stock_screening.jsonl", ss)

    total = len(ta) + len(fa) + len(ns) + len(fr) + len(ss)
    print(f"\nTotal: {total} questions generated across 5 categories.")


if __name__ == "__main__":
    main()
