"""Plugin-local domain errors for ml22 (ValueError: 422 in /predict via
registry.extra_predict_exceptions, 400 in /train).

Kept inside the plugin, like ml24, instead of app/domain/services/exceptions.py.
"""


class SourceDataError(ValueError):
    """Raised when the source files (milk_prices.csv, dairy_product_prices.csv and the two
    Investing.com futures CSVs, as written by scripts/ingest_v15_sources.py) are missing,
    duplicated in the ZIP or do not have the canonical format."""


class InsufficientHistoryError(ValueError):
    """Raised when the sources do not cover enough weeks: inference needs the 12-week GRU window
    after the 52-week rolling features; training needs at least one target per horizon and
    enough weeks for the inner validation split."""
