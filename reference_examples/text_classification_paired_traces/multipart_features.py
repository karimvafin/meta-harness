"""Infer a field separator from labeled transformations across contexts."""

from collections import Counter


def infer_separator(groups: dict[str, dict[str, str]]) -> str:
    votes: Counter[str] = Counter()
    for pairs in groups.values():
        for source, answer in pairs.items():
            counts = Counter(answer)
            votes.update(
                c for c in set(answer[1:-1]) - set(source)
                if not c.isspace() and not c.isalnum() and counts[c] == 1
            )
    leaders = votes.most_common(2)
    if not leaders or leaders[0][1] < 2:
        return ""
    if len(leaders) == 2 and leaders[0][1] == leaders[1][1]:
        return ""
    return leaders[0][0]
