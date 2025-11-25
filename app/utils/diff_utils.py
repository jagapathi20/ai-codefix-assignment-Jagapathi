# app/utils/diff_utils.py

from __future__ import annotations

import difflib
from typing import Optional


def compute_unified_diff(
    original: str,
    modified: str,
    fromfile: str = "original",
    tofile: str = "fixed",
) -> str:
    """
    Compute a unified diff between the original and modified code.

    Args:
        original: The original code as a single string.
        modified: The modified code as a single string.
        fromfile: Optional label for the original version (shown in diff header).
        tofile: Optional label for the modified version (shown in diff header).

    Returns:
        A unified diff as a single string. If there is no difference, this may be empty.
    """
    # Keep line endings so diff is more natural for code
    original_lines = original.splitlines(keepends=True)
    modified_lines = modified.splitlines(keepends=True)

    diff_iter = difflib.unified_diff(
        original_lines,
        modified_lines,
        fromfile=fromfile,
        tofile=tofile,
        lineterm="",  # avoid adding extra newlines
    )

    # Join into a single string with newlines
    diff_text = "\n".join(diff_iter)
    return diff_text
