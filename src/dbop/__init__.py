"""Analytical gated-MLP primitives and Dominant-Beacon Orthogonal Preemption (DBOP)."""

from .primitives import (
    ExpertBuilder,
    check_spectral_product_lower_bound,
    construct_orthogonal_beacon_basis,
    gated_activation,
    inverse_rmsnorm_read_vector,
    step_gate_off_bound,
    step_gate_on_bound,
    unembedding_preimage,
)
from .cold_experts import (
    compute_routing_gini,
    count_expert_routings,
    select_cold_experts,
    verify_beacon_preemption_margin,
)

__all__ = [
    "ExpertBuilder",
    "check_spectral_product_lower_bound",
    "compute_routing_gini",
    "construct_orthogonal_beacon_basis",
    "count_expert_routings",
    "gated_activation",
    "inverse_rmsnorm_read_vector",
    "select_cold_experts",
    "step_gate_off_bound",
    "step_gate_on_bound",
    "unembedding_preimage",
    "verify_beacon_preemption_margin",
]
