"""Aggregate per-image diagnostic events into one bounded warning summary per category."""

import collections.abc
import logging

# Per-image evidence is one DEBUG line per image, so WARNING volume never scales
# with the sequence length; the category leads so a reader can group the lines.
ITEM_LOG_TEMPLATE = "%s: %s"
ITEM_DETAIL_LOG_TEMPLATE = "%s: %s (%s)"


class CategoryWarningAggregator:
    """Log per-image events at DEBUG and emit one bounded WARNING summary per category."""

    def __init__(self, target_logger: logging.Logger) -> None:
        self._target_logger = target_logger
        # `collections.Counter` keeps first-insertion order while counting, which is
        # the order the summaries must follow.
        self._counts: collections.Counter[str] = collections.Counter()

    def record_item(
        self,
        category: str,
        relative_posix_path: str,
        detail: str | None = None,
    ) -> None:
        """Emit one DEBUG line with the relative POSIX path and count the category.

        Args:
            category: Fixed diagnostic category, never a per-image message.
            relative_posix_path: Path relative to the input directory, so no host
                filesystem root ever reaches the log.
            detail: Optional extra reason text, for example a decode failure cause.
        """
        if detail is None:
            self._target_logger.debug(ITEM_LOG_TEMPLATE, category, relative_posix_path)
        else:
            self._target_logger.debug(
                ITEM_DETAIL_LOG_TEMPLATE,
                category,
                relative_posix_path,
                detail,
            )
        self._counts[category] += 1

    def count_for(self, category: str) -> int:
        """Return how many images were recorded under the category."""
        return self._counts[category]

    @property
    def total_count(self) -> int:
        """Return how many images were recorded across all categories."""
        return sum(self._counts.values())

    def emit_summaries(
        self,
        format_summary: collections.abc.Callable[[str, int], str],
    ) -> None:
        """Emit one WARNING per recorded category in insertion order.

        Args:
            format_summary: Render the console wording from a category and its count.
        """
        # A count only exists once an image was recorded for it, so every stored
        # count is positive and a zero-count category needs no suppression here.
        for category, count in self._counts.items():
            self._target_logger.warning(format_summary(category, count))
