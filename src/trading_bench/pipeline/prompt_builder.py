from trading_bench.models.question import Category, Question

SYSTEM_PROMPTS: dict[Category, str] = {
    Category.TECHNICAL_ANALYSIS: (
        "You are an expert technical analyst. Analyze the provided price data and chart patterns. "
        "Identify trends, support/resistance levels, key indicators, and provide actionable insights. "
        "Be specific with price levels and use proper technical analysis terminology."
    ),
    Category.FUNDAMENTAL_ANALYSIS: (
        "You are an expert fundamental analyst. Analyze the provided financial statements and metrics. "
        "Evaluate the company's financial health, growth prospects, and intrinsic value. "
        "Show your calculations and reasoning step by step."
    ),
    Category.NEWS_SENTIMENT: (
        "You are an expert financial news analyst. Analyze the provided news content for market impact. "
        "Classify sentiment, identify affected securities, predict price direction and magnitude, "
        "and assess the time horizon of the impact."
    ),
    Category.FINANCIAL_REASONING: (
        "You are an expert financial analyst with strong quantitative skills. "
        "Solve the provided financial problem step by step, showing all calculations clearly. "
        "Provide precise numerical answers."
    ),
    Category.STOCK_SCREENING: (
        "You are an expert stock screener. Based on the given criteria and data, "
        "identify stocks that match the screening parameters. Rank them by relevance "
        "and provide clear justification for each selection."
    ),
}


class PromptBuilder:
    @staticmethod
    def build(question: Question) -> tuple[str, str]:
        system_prompt = SYSTEM_PROMPTS.get(question.category, "You are a helpful financial analyst.")

        user_prompt = question.question
        if question.context:
            user_prompt = f"{question.context}\n\n---\n\n{question.question}"

        return system_prompt, user_prompt
