# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
"""tailsvm: risk-aware support vector machines.

Ordinal SVMs that return calibrated predictive distributions over ordered labels, a linear SVM
that minimises the conditional value at risk of its hinge losses, rankers built on lower-tail
risk, and conformal risk control for recommendation sets. The mathematics is in the docstrings
and in docs/theory.md of the repository.
"""

from .conformal import ConformalRiskControl, exposure, observed_minus_catalogue, risk_floor
from .ordinal import OrdinalSVM, PlattScaler, ThresholdSVM, exceedance_to_dist, rearrange
from .rankers import cvar_rank, lexicographic, rank, score
from .risk import (
    cvar_order_gap,
    cvar_rounding_bound,
    lower_cvar,
    lower_cvar_exact,
    lower_cvar_variational,
    mean,
    prob_at_most,
    wasserstein1,
)

__version__ = "0.2.3"

__all__ = [
    "ConformalRiskControl",
    "OrdinalSVM",
    "PlattScaler",
    "ThresholdSVM",
    "cvar_order_gap",
    "cvar_rank",
    "cvar_rounding_bound",
    "exceedance_to_dist",
    "exposure",
    "lexicographic",
    "lower_cvar",
    "lower_cvar_exact",
    "lower_cvar_variational",
    "mean",
    "observed_minus_catalogue",
    "prob_at_most",
    "rank",
    "rearrange",
    "risk_floor",
    "score",
    "wasserstein1",
]


def __getattr__(name):  # CVaRSVM needs the optional cvxpy dependency
    if name == "CVaRSVM":
        from .cvar_svm import CVaRSVM

        return CVaRSVM
    raise AttributeError(name)
