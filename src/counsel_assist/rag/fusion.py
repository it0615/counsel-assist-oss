from __future__ import annotations

from counsel_assist.config import RagConfig
from counsel_assist.models import SearchCandidate


def channel_fusion_score(candidate: SearchCandidate, config: RagConfig) -> float:
    """Fuse lexical/vector channels without hiding the contribution of either rank."""
    weights = config.weights
    if config.fusion_mode == "weighted":
        return (
            weights.vector * candidate.vector_score
            + weights.lexical * candidate.lexical_score
        )
    return (
        weights.vector * reciprocal_rank(candidate.vector_rank, config.rrf_k)
        + weights.lexical * reciprocal_rank(candidate.lexical_rank, config.rrf_k)
    )


def reciprocal_rank(rank: int | None, k: int) -> float:
    if rank is None:
        return 0.0
    # Normalize rank 1 to 1.0 so weighted and RRF traces stay comparable.
    return (k + 1) / (k + rank)
