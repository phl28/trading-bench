import pytest
from pydantic import ValidationError
from trading_bench.models.question import (
    Category,
    Difficulty,
    EvalMethod,
    Question,
    QuestionMetadata,
    RubricItem,
)
from trading_bench.models.answer import LLMAnswer
from trading_bench.models.evaluation import Evaluation, RubricScore
from trading_bench.models.leaderboard import CategoryScore, Leaderboard, LeaderboardEntry


def test_question_valid():
    q = Question(
        id="ta_001",
        category=Category.TECHNICAL_ANALYSIS,
        difficulty=Difficulty.MEDIUM,
        question="Analyze this chart",
        context="Date,Open,High,Low,Close,Volume\n2024-01-01,100,105,99,103,1000000",
        eval_method=EvalMethod.LLM_JUDGE,
        rubric=[RubricItem(criterion="trend", weight=0.5)],
    )
    assert q.id == "ta_001"
    assert q.category == Category.TECHNICAL_ANALYSIS


def test_question_all_categories():
    for cat in Category:
        q = Question(
            id=f"test_{cat.value}",
            category=cat,
            difficulty=Difficulty.EASY,
            question="Test",
            eval_method=EvalMethod.GROUND_TRUTH,
        )
        assert q.category == cat


def test_question_metadata_defaults():
    q = Question(
        id="test",
        category=Category.TECHNICAL_ANALYSIS,
        difficulty=Difficulty.EASY,
        question="Test",
        eval_method=EvalMethod.GROUND_TRUTH,
    )
    assert q.metadata.ticker is None
    assert q.metadata.actual_direction is None


def test_rubric_item_weight_bounds():
    RubricItem(criterion="test", weight=0.0)
    RubricItem(criterion="test", weight=1.0)
    with pytest.raises(ValidationError):
        RubricItem(criterion="test", weight=1.5)
    with pytest.raises(ValidationError):
        RubricItem(criterion="test", weight=-0.1)


def test_llm_answer():
    a = LLMAnswer(
        question_id="ta_001",
        model="gpt-4.1",
        provider="litellm",
        raw_response="The stock is bullish",
        latency_ms=1500.5,
        input_tokens=100,
        output_tokens=50,
    )
    assert a.model == "gpt-4.1"
    assert a.latency_ms == 1500.5


def test_evaluation():
    e = Evaluation(
        question_id="ta_001",
        model="gpt-4.1",
        eval_method=EvalMethod.LLM_JUDGE,
        overall_score=0.85,
        rubric_scores=[
            RubricScore(criterion="trend", score=0.9, reasoning="Good"),
        ],
        judge_model="gemini/gemini-2.5-pro",
    )
    assert e.overall_score == 0.85
    assert len(e.rubric_scores) == 1


def test_evaluation_score_bounds():
    with pytest.raises(ValidationError):
        Evaluation(
            question_id="test",
            model="test",
            eval_method=EvalMethod.GROUND_TRUTH,
            overall_score=1.5,
        )


def test_leaderboard_ranking():
    lb = Leaderboard(
        run_id="test",
        entries=[
            LeaderboardEntry(model="model_a", overall_score=0.7, num_questions=10),
            LeaderboardEntry(model="model_b", overall_score=0.9, num_questions=10),
            LeaderboardEntry(model="model_c", overall_score=0.8, num_questions=10),
        ],
    )
    ranked = lb.ranked
    assert ranked[0].model == "model_b"
    assert ranked[1].model == "model_c"
    assert ranked[2].model == "model_a"


def test_category_score():
    cs = CategoryScore(
        category=Category.TECHNICAL_ANALYSIS,
        score=0.85,
        num_questions=5,
    )
    assert cs.score == 0.85
