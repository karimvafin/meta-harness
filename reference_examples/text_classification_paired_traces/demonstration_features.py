"""Text features shared by the demonstration-based memory systems."""

import re

_CONTEXT = re.compile(r"^(?:context|category|task):[ \t]*(\S[^\n]*)", re.I | re.M)
_PAYLOAD = re.compile(r"^(?:input|question|text):[ \t]*(\S[^\n]*)", re.I | re.M)


def question_fields(text: str) -> tuple[str, str]:
    context = _CONTEXT.search(text)
    payload = _PAYLOAD.search(text)
    return (
        context[1].strip().casefold() if context else "",
        payload[1].strip() if payload else text.strip(),
    )


def character_ngrams(text: str) -> set[str]:
    return {
        text[start : start + width]
        for width in (3, 4, 5)
        for start in range(len(text) - width + 1)
    }


def question_features(text: str) -> tuple[str, set[str]]:
    context, payload = question_fields(text)
    return context, character_ngrams(payload) or {payload}
