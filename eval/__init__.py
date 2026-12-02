"""Host-preservation evaluation harness (perplexity, paired bootstrap CIs, logit agreement, routing hits)."""

from .host_preservation import (
    assert_disjoint_splits,
    count_compiled_expert_hits,
    evaluate_perplexity_and_agreement,
    hash_token_chunks,
    paired_bootstrap_delta_ppl,
)

__all__ = [
    "assert_disjoint_splits",
    "count_compiled_expert_hits",
    "evaluate_perplexity_and_agreement",
    "hash_token_chunks",
    "paired_bootstrap_delta_ppl",
]
