import json
from trading_bench.models.question import Question, EvalMethod
from trading_bench.models.answer import LLMAnswer
from trading_bench.models.evaluation import Evaluation, RubricScore
from trading_bench.providers.litellm_provider import LiteLLMProvider


JUDGE_SYSTEM_PROMPT = """You are an expert financial analyst evaluating LLM responses to finance/trading questions.

You will receive:
1. The original question with context
2. The LLM's response
3. A scoring rubric with criteria
4. An optional reference answer

Score each rubric criterion from 0.0 to 1.0:
- 1.0 = Excellent, fully addresses the criterion
- 0.7-0.9 = Good, mostly addresses with minor gaps
- 0.4-0.6 = Partial, addresses some aspects but has notable gaps
- 0.1-0.3 = Poor, largely misses the criterion
- 0.0 = Does not address the criterion at all

Respond ONLY with valid JSON in this exact format:
{
  "scores": [
    {"criterion": "<criterion name>", "score": <0.0-1.0>, "reasoning": "<brief explanation>"}
  ],
  "overall_reasoning": "<1-2 sentence summary>"
}"""


class LLMJudgeEvaluator:
    def __init__(self, judge_model: str, provider: LiteLLMProvider | None = None):
        self.judge_model = judge_model
        self.provider = provider or LiteLLMProvider(timeout=180)

    async def evaluate(self, question: Question, answer: LLMAnswer) -> Evaluation:
        rubric_text = "\n".join(
            f"- {item.criterion} (weight: {item.weight})" for item in question.rubric
        )

        prompt = f"""## Question
{question.question}

## Context
{question.context}

## LLM Response
{answer.raw_response}

## Scoring Rubric
{rubric_text}
"""
        if question.expected_answer:
            prompt += f"\n## Reference Answer\n{question.expected_answer}\n"

        try:
            judge_answer = await self.provider.complete(
                model=self.judge_model,
                prompt=prompt,
                system_prompt=JUDGE_SYSTEM_PROMPT,
                temperature=0.0,
                max_tokens=2048,
            )
            result = self._parse_judge_response(judge_answer.raw_response, question)
        except Exception as e:
            result = Evaluation(
                question_id=question.id,
                model=answer.model,
                eval_method=EvalMethod.LLM_JUDGE,
                overall_score=0.0,
                judge_model=self.judge_model,
                judge_reasoning=f"Judge error: {e}",
            )

        result.question_id = question.id
        result.model = answer.model
        result.judge_model = self.judge_model
        return result

    def _parse_judge_response(self, raw: str, question: Question) -> Evaluation:
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            cleaned = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

        data = json.loads(cleaned)
        scores_data = data.get("scores", [])

        rubric_scores: list[RubricScore] = []
        for s in scores_data:
            rubric_scores.append(RubricScore(
                criterion=s["criterion"],
                score=max(0.0, min(1.0, float(s["score"]))),
                reasoning=s.get("reasoning", ""),
            ))

        if rubric_scores and question.rubric:
            weight_map = {item.criterion.lower(): item.weight for item in question.rubric}
            total_weight = 0.0
            weighted_sum = 0.0
            for rs in rubric_scores:
                w = weight_map.get(rs.criterion.lower(), 1.0)
                weighted_sum += rs.score * w
                total_weight += w
            overall = weighted_sum / total_weight if total_weight > 0 else 0.0
        elif rubric_scores:
            overall = sum(rs.score for rs in rubric_scores) / len(rubric_scores)
        else:
            overall = 0.0

        return Evaluation(
            question_id="",
            model="",
            eval_method=EvalMethod.LLM_JUDGE,
            overall_score=max(0.0, min(1.0, overall)),
            rubric_scores=rubric_scores,
            judge_reasoning=data.get("overall_reasoning", ""),
        )
