# M2: tìm ứng viên tên nhân vật bằng quy tắc; không kết luận đây là tên thật hoặc PII.
"""Conservative CPU heuristics for surfacing possible English character names."""

from __future__ import annotations

import re
from collections import Counter

_CAPITALIZED = re.compile(r"\b[A-Z][a-z]+(?:[-'][A-Z][a-z]+)?\b")
_EXPLICIT = re.compile(
    r"\b(?:named|called|said|says|asked|replied|answered|shouted|whispered|cried)\s+([A-Z][a-z]+)\b"
    r"|\b([A-Z][a-z]+)\s+(?:said|says|asked|replied|answered|shouted|whispered|cried)\b"
    r"|,\s*([A-Z][a-z]+)\s*[,!?]"
)
_COMMON_NON_NAME_WORDS = {
    "A", "After", "All", "An", "And", "At", "Because", "Before", "But", "By",
    "Bye", "Finally", "First", "Good", "He", "Her", "Here", "Hi", "His", "How", "I", "If",
    "In", "It", "Later", "Look", "Meanwhile", "Next", "No", "Now", "Oh", "Once",
    "One", "She", "So", "The", "Their", "Then", "There", "They", "This", "Today",
    "Thank", "Tomorrow", "We", "What", "When", "Where", "While", "Who", "Why", "Yes", "You",
}


# Dùng dấu hiệu tên trong lời thoại và từ viết hoa lặp ngoài đầu câu; có thể bỏ sót hoặc báo nhầm.
def extract_name_candidates(text: str) -> list[str]:
    """Return possible character names; results are prompts for review, not labels.

    A name is surfaced when an explicit dialogue/name cue occurs, or when a
    capitalized token repeats and appears away from sentence starts. This is
    intentionally conservative and incomplete; the model and human reviewer
    must check the English story for missed names and false positives.
    """
    if not isinstance(text, str) or not text.strip():
        return []
    explicit = set()
    for match in _EXPLICIT.finditer(text):
        explicit.update(group for group in match.groups() if group)
    matches = list(_CAPITALIZED.finditer(text))
    counts = Counter(match.group() for match in matches)
    non_initial = set()
    for match in matches:
        prefix = text[:match.start()]
        sentence_prefix = re.split(r"[.!?\n]+", prefix)[-1]
        # A token after only whitespace/quotes at the sentence boundary is a
        # sentence-initial word, which is weak evidence of a proper name.
        if sentence_prefix.strip(" \t\r\"'“”‘’()[]{}"):
            non_initial.add(match.group())
    found = {name for name in explicit if name not in _COMMON_NON_NAME_WORDS} | {
        name for name, count in counts.items()
        if count >= 2 and name in non_initial and name not in _COMMON_NON_NAME_WORDS
    }
    order = {}
    for match in matches:
        name = match.group()
        if name in found:
            order.setdefault(name.casefold(), (match.start(), name))
    return [name for _, name in sorted(order.values())]
