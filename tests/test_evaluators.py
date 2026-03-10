import pytest
from trading_bench.models.question import Category, Difficulty, EvalMethod, Question, QuestionMetadata
from trading_bench.models.answer import LLMAnswer
from trading_bench.evaluators.ground_truth import GroundTruthEvaluator
from trading_bench.evaluators.backtest import BacktestEvaluator


@pytest.fixture
def ground_truth_evaluator():
    return GroundTruthEvaluator(tolerance=0.05)


@pytest.fixture
def backtest_evaluator():
    return BacktestEvaluator()


def _make_question(**kwargs) -> Question:
    defaults = dict(
        id="test_001",
        category=Category.FINANCIAL_REASONING,
        difficulty=Difficulty.EASY,
        question="Test question",
        eval_method=EvalMethod.GROUND_TRUTH,
    )
    defaults.update(kwargs)
    return Question(**defaults)


def _make_answer(response: str, model: str = "test-model") -> LLMAnswer:
    return LLMAnswer(
        question_id="test_001",
        model=model,
        provider="test",
        raw_response=response,
        latency_ms=100,
    )


@pytest.mark.asyncio
async def test_ground_truth_exact_match(ground_truth_evaluator):
    q = _make_question(expected_answer="42")
    a = _make_answer("The answer is 42.")
    ev = await ground_truth_evaluator.evaluate(q, a)
    assert ev.overall_score == 1.0


@pytest.mark.asyncio
async def test_ground_truth_numeric_tolerance(ground_truth_evaluator):
    q = _make_question(expected_answer="100")
    a = _make_answer("The result is approximately 103")
    ev = await ground_truth_evaluator.evaluate(q, a)
    assert ev.overall_score == 1.0


@pytest.mark.asyncio
async def test_ground_truth_numeric_fail(ground_truth_evaluator):
    q = _make_question(expected_answer="100")
    a = _make_answer("The result is 200")
    ev = await ground_truth_evaluator.evaluate(q, a)
    assert ev.overall_score == 0.0


@pytest.mark.asyncio
async def test_ground_truth_keyword_match(ground_truth_evaluator):
    q = _make_question(expected_answer="The stock is overvalued based on P/E ratio")
    a = _make_answer("Based on the P/E ratio analysis, the stock appears overvalued")
    ev = await ground_truth_evaluator.evaluate(q, a)
    assert ev.overall_score > 0.5


@pytest.mark.asyncio
async def test_ground_truth_no_expected(ground_truth_evaluator):
    q = _make_question(expected_answer=None)
    a = _make_answer("Some response")
    ev = await ground_truth_evaluator.evaluate(q, a)
    assert ev.overall_score == 0.0


@pytest.mark.asyncio
async def test_ground_truth_multiple_numbers(ground_truth_evaluator):
    q = _make_question(expected_answer="Revenue: $500M, Net Income: $100M")
    a = _make_answer("The company has revenue of $500 million and net income of $100 million")
    ev = await ground_truth_evaluator.evaluate(q, a)
    assert ev.overall_score == 1.0


@pytest.mark.asyncio
async def test_backtest_correct_direction(backtest_evaluator):
    q = _make_question(
        eval_method=EvalMethod.BACKTEST,
        metadata=QuestionMetadata(actual_direction="up", actual_return=0.05),
    )
    a = _make_answer("I'm bullish on this stock. I expect it to rise in the coming weeks.")
    ev = await backtest_evaluator.evaluate(q, a)
    assert ev.overall_score > 0.0
    assert any(rs.criterion == "direction_accuracy" and rs.score == 1.0 for rs in ev.rubric_scores)


@pytest.mark.asyncio
async def test_backtest_wrong_direction(backtest_evaluator):
    q = _make_question(
        eval_method=EvalMethod.BACKTEST,
        metadata=QuestionMetadata(actual_direction="up", actual_return=0.05),
    )
    a = _make_answer("I'm bearish. The stock will decline significantly.")
    ev = await backtest_evaluator.evaluate(q, a)
    assert any(rs.criterion == "direction_accuracy" and rs.score == 0.0 for rs in ev.rubric_scores)


@pytest.mark.asyncio
async def test_backtest_no_metadata(backtest_evaluator):
    q = _make_question(eval_method=EvalMethod.BACKTEST)
    a = _make_answer("Bullish")
    ev = await backtest_evaluator.evaluate(q, a)
    assert ev.overall_score == 0.0
