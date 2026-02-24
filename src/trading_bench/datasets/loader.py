import json
from pathlib import Path
from pydantic import ValidationError
from trading_bench.models.question import Category, Question
from trading_bench.config import DATASETS_DIR

CATEGORY_FILES: dict[Category, str] = {
    Category.TECHNICAL_ANALYSIS: "technical_analysis.jsonl",
    Category.FUNDAMENTAL_ANALYSIS: "fundamental_analysis.jsonl",
    Category.NEWS_SENTIMENT: "news_sentiment.jsonl",
    Category.FINANCIAL_REASONING: "financial_reasoning.jsonl",
    Category.STOCK_SCREENING: "stock_screening.jsonl",
}


def load_dataset(
    category: Category,
    datasets_dir: Path | None = None,
) -> list[Question]:
    base = datasets_dir or DATASETS_DIR
    path = base / CATEGORY_FILES[category]
    if not path.exists():
        return []
    questions: list[Question] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            questions.append(Question.model_validate(data))
    return questions


def load_all_datasets(
    categories: list[Category] | None = None,
    datasets_dir: Path | None = None,
) -> list[Question]:
    cats = categories or list(Category)
    questions: list[Question] = []
    for cat in cats:
        questions.extend(load_dataset(cat, datasets_dir))
    return questions


def validate_dataset(
    category: Category,
    datasets_dir: Path | None = None,
) -> list[str]:
    base = datasets_dir or DATASETS_DIR
    path = base / CATEGORY_FILES[category]
    errors: list[str] = []
    if not path.exists():
        errors.append(f"File not found: {path}")
        return errors
    with open(path) as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                Question.model_validate(data)
            except json.JSONDecodeError as e:
                errors.append(f"Line {i}: Invalid JSON — {e}")
            except ValidationError as e:
                errors.append(f"Line {i}: Validation error — {e}")
    return errors
