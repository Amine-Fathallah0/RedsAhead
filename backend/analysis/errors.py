# backend/analysis/errors.py
"""The two errors analysis raises on purpose. Each subclasses the standard
exception it means, and the API maps exactly these two - so a different
ValueError (pydantic's ValidationError is one) stays a 500, not a 422."""


class NotFound(LookupError):
    """An id or date that doesn't exist in the data. The API answers 404."""


class InvalidChoice(ValueError):
    """A parameter outside its allowed values: an unknown metric, unit,
    grouping or competition. The API answers 422."""
