def recall_at_k(
    retrieved_ids: list[str], relevant_ids: list[str], k: int = 5
) -> float:
    """Fraction of all relevant chunks found in the first k results."""
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    retrieved = set(retrieved_ids[:k])
    return len(retrieved & relevant) / len(relevant)


def precision_at_k(
    retrieved_ids: list[str], relevant_ids: list[str], k: int = 5
) -> float:
    """Fraction of the first k result positions that are relevant."""
    if k < 1:
        raise ValueError("k must be at least 1")
    relevant = set(relevant_ids)
    retrieved = retrieved_ids[:k]
    return sum(item in relevant for item in retrieved) / k


def reciprocal_rank(
    retrieved_ids: list[str], relevant_ids: list[str]
) -> float:
    """Reciprocal position of the first relevant result."""
    relevant = set(relevant_ids)
    for rank, item in enumerate(retrieved_ids, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0