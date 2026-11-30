"""Concise errors for PAF's user-facing streams and task records."""

from pydantic_ai.exceptions import UnexpectedModelBehavior


def model_error_detail(exc: BaseException) -> str:
    """Include the bounded underlying cause of an exhausted model retry."""
    detail = str(exc)
    if isinstance(exc, UnexpectedModelBehavior) and exc.__cause__ is not None:
        cause = str(exc.__cause__).strip()
        if cause and cause not in detail:
            detail += f"; cause: {cause[:500]}"
    return detail
