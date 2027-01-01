"""Semantic Consistency (SC) and Perceptual Quality (PQ) with a VIEScore judge."""

import ast
import json

from PIL import Image

from .viescore_prompts import PQ_PROMPT, SC_PROMPT


class JudgeError(ValueError):
    """The judge did not return two valid scores."""


def parse_scores(response: str) -> tuple[float, float]:
    """Read `{"score": [a, b], ...}`, or a bare `[a, b]`, from a judge response."""
    for opening, closing in ("{}", "[]"):
        start, end = response.find(opening), response.rfind(closing)
        if 0 <= start < end:
            text = response[start : end + 1].replace("\n", " ")
            break
    else:
        raise JudgeError("no score found")
    try:
        answer = json.loads(text)
    except json.JSONDecodeError:
        try:
            answer = ast.literal_eval(text)
        except (ValueError, SyntaxError) as error:
            raise JudgeError("malformed answer") from error

    scores = answer.get("score") if isinstance(answer, dict) else answer
    if not isinstance(scores, list) or len(scores) != 2 or any(isinstance(score, bool) for score in scores):
        raise JudgeError("expected a list of two scores")
    try:
        first, second = (float(score) for score in scores)
    except (TypeError, ValueError) as error:
        raise JudgeError("score is not numeric") from error
    if not (0 <= first <= 10 and 0 <= second <= 10):
        raise JudgeError("score outside [0, 10]")
    return first, second


class VIEScore:
    def __init__(self, judge, attempts: int = 2):
        self.judge = judge
        self.attempts = attempts

    def ask(self, images: list[Image.Image], prompt: str) -> tuple[float, float]:
        request = prompt
        for attempt in range(1, self.attempts + 1):
            response = self.judge.generate(images, request)
            try:
                return parse_scores(response)
            except JudgeError:
                if attempt == self.attempts:
                    raise
                request = (
                    f"{prompt}\n\nThe previous response was invalid: {response}\n"
                    'Return exactly one JSON object with "score": [score1, score2] and "reasoning": "...".'
                )

    def __call__(self, reference: Image.Image, edited: Image.Image, instruction: str) -> dict[str, float]:
        if edited.size != reference.size:
            edited = edited.resize(reference.size)
        success, overediting = self.ask([reference, edited], SC_PROMPT.replace("<instruction>", instruction))
        naturalness, artifacts = self.ask([edited], PQ_PROMPT)
        return {"SC": min(success, overediting), "PQ": min(naturalness, artifacts)}
