import json
from pathlib import Path

import pytest
from trading_bench.models.question import Category, Difficulty, EvalMethod, Question, RubricItem
from trading_bench.models.answer import LLMAnswer
from trading_bench.models.evaluation import Evaluation
from trading_bench.datasets.loader import load_dataset, load_all_datasets, validate_dataset
from trading_bench.pipeline.prompt_builder import PromptBuilder
from trading_bench.scoring.aggregator import ScoreAggregator
from trading_bench.scoring.leaderboard import build_leaderboard
from trading_bench.output.formatters import format_table, format_json, format_markdown


def test_load_all_datasets():
    questions = load_all_datasets()
    assert len(questions) > 0
    categories_found = {q.category for q in questions}
    assert len(categories_found) >= 1


def test_load_dataset_by_category():
    for cat in Category:
        questions = load_all_datasets([cat])
        for q in questions:
            assert q.category == cat


def test_validate_datasets():
    for cat in Category:
        errors = validate_dataset(cat)
        assert errors == [], f"{cat.value} has errors: {errors}"


def test_prompt_builder():
    q = Question(
        id="test",
        category=Category.TECHNICAL_ANALYSIS,
        difficulty=Difficulty.EASY,
        question="What is the trend?",
        context="Date,Close\n2024-01-01,100",
        eval_method=EvalMethod.LLM_JUDGE,
    )
    system, user = PromptBuilder.build(q)
    assert "technical analyst" in system.lower()
    assert "What is the trend?" in user
    assert "Date,Close" in user


def test_prompt_builder_no_context():
    q = Question(
        id="test",
        category=Category.FINANCIAL_REASONING,
        difficulty=Difficulty.EASY,
        question="Calculate the P/E ratio",
        eval_method=EvalMethod.GROUND_TRUTH,
    )
    system, user = PromptBuilder.build(q)
    assert user == "Calculate the P/E ratio"


def test_score_aggregator():
    questions = [
        Question(id="q1", category=Category.TECHNICAL_ANALYSIS, difficulty=Difficulty.EASY,
                 question="Q1", eval_method=EvalMethod.LLM_JUDGE),
        Question(id="q2", category=Category.TECHNICAL_ANALYSIS, difficulty=Difficulty.EASY,
                 question="Q2", eval_method=EvalMethod.LLM_JUDGE),
        Question(id="q3", category=Category.FINANCIAL_REASONING, difficulty=Difficulty.EASY,
                 question="Q3", eval_method=EvalMethod.GROUND_TRUTH),
    ]
    evals = [
        Evaluation(question_id="q1", model="m1", eval_method=EvalMethod.LLM_JUDGE, overall_score=0.8),
        Evaluation(question_id="q2", model="m1", eval_method=EvalMethod.LLM_JUDGE, overall_score=0.6),
        Evaluation(question_id="q3", model="m1", eval_method=EvalMethod.GROUND_TRUTH, overall_score=1.0),
    ]
    cat_scores = ScoreAggregator.aggregate_by_category(evals, questions)
    assert len(cat_scores) == 2

    ta_score = next(cs for cs in cat_scores if cs.category == Category.TECHNICAL_ANALYSIS)
    assert ta_score.score == pytest.approx(0.7)
    assert ta_score.num_questions == 2

    fr_score = next(cs for cs in cat_scores if cs.category == Category.FINANCIAL_REASONING)
    assert fr_score.score == pytest.approx(1.0)


def test_overall_score():
    from trading_bench.models.leaderboard import CategoryScore
    scores = [
        CategoryScore(category=Category.TECHNICAL_ANALYSIS, score=0.8, num_questions=5),
        CategoryScore(category=Category.FINANCIAL_REASONING, score=0.6, num_questions=5),
    ]
    overall = ScoreAggregator.overall_score(scores)
    assert overall == pytest.approx(0.7)


def test_build_leaderboard():
    questions = [
        Question(id="q1", category=Category.TECHNICAL_ANALYSIS, difficulty=Difficulty.EASY,
                 question="Q1", eval_method=EvalMethod.LLM_JUDGE),
    ]
    answers = [
        LLMAnswer(question_id="q1", model="m1", provider="test", raw_response="resp", latency_ms=100),
        LLMAnswer(question_id="q1", model="m2", provider="test", raw_response="resp", latency_ms=200),
    ]
    evals = [
        Evaluation(question_id="q1", model="m1", eval_method=EvalMethod.LLM_JUDGE, overall_score=0.9),
        Evaluation(question_id="q1", model="m2", eval_method=EvalMethod.LLM_JUDGE, overall_score=0.7),
    ]
    lb = build_leaderboard("test", answers, evals, questions)
    assert lb.run_id == "test"
    assert len(lb.entries) == 2
    assert lb.ranked[0].model == "m1"


def test_format_table():
    from trading_bench.models.leaderboard import Leaderboard, LeaderboardEntry, CategoryScore
    lb = Leaderboard(
        run_id="test",
        entries=[
            LeaderboardEntry(
                model="model_a",
                overall_score=0.85,
                category_scores=[CategoryScore(category=Category.TECHNICAL_ANALYSIS, score=0.85, num_questions=5)],
                avg_latency_ms=1500,
                num_questions=5,
            ),
        ],
    )
    table = format_table(lb)
    assert table is not None


def test_format_json():
    from trading_bench.models.leaderboard import Leaderboard, LeaderboardEntry
    lb = Leaderboard(
        run_id="test",
        entries=[LeaderboardEntry(model="m1", overall_score=0.8, num_questions=5)],
    )
    result = format_json(lb)
    data = json.loads(result)
    assert data["run_id"] == "test"


def test_format_markdown():
    from trading_bench.models.leaderboard import Leaderboard, LeaderboardEntry
    lb = Leaderboard(
        run_id="test",
        entries=[LeaderboardEntry(model="m1", overall_score=0.8, num_questions=5)],
    )
    md = format_markdown(lb)
    assert "# Leaderboard" in md
    assert "m1" in md
