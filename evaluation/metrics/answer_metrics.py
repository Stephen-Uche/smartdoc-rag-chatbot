import re


REFUSAL_PHRASES = (
    "could not find",
    "cannot find",
    "not available in the documents",
    "not in the provided context",
    "do not have enough information",
)


def term_correctness(answer: str, expected_terms: list[str]) -> float:
    """Return the fraction of required terms present in the answer."""
    if not expected_terms:
        return 1.0
    normalized = answer.casefold()
    matches = sum(term.casefold() in normalized for term in expected_terms)
    return matches / len(expected_terms)


def correctly_refused(answer: str) -> bool:
    normalized = answer.casefold()
    return any(phrase in normalized for phrase in REFUSAL_PHRASES)


def citation_numbers(answer: str) -> list[int]:
    """Extract citation numbers from text such as [Source 1]."""
    return [
        int(value)
        for value in re.findall(r"\[Source\s+(\d+)\]", answer, re.I)
    ]


def citation_accuracy(answer: str, source_count: int) -> float:
    """Fraction of citations that point to an existing retrieved source."""
    citations = citation_numbers(answer)
    if not citations:
        return 0.0
    valid = sum(1 <= citation <= source_count for citation in citations)
    return valid / len(citations)