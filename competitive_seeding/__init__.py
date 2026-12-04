"""Competitive seeding: which customers are worth acquiring when the rival reprices.

Tools for a duopoly with probabilistic choice and local network effects on any contact
network between consumer groups:

- Market: baseline, Nash prices and their exact derivatives
- source_values: value of each source at fixed and at competitive prices, the strategic
  identity N - F = Q_B * dp_A and the recipient weights behind it
- optimal_campaign: best acquisition of a given mass under either renewal rule, with KKT checks
- networks: contact-matrix generators (complete, star, cycle, low-rank kernel, random graphs)
"""
from .model import Market, NashState, hotelling_groups
from .values import (source_values, recipient_weights, recipient_weights_symmetric,
                     margin_lean_and_reach, premium_decomposition, centralities,
                     is_symmetric)
from .campaign import optimal_campaign, min_cost_campaign, first_order_shift, campaign_value, cost, cutoff
from . import networks

__all__ = ["Market", "NashState", "hotelling_groups", "source_values", "recipient_weights",
           "recipient_weights_symmetric", "margin_lean_and_reach", "premium_decomposition", "centralities",
           "is_symmetric", "optimal_campaign", "first_order_shift", "min_cost_campaign", "campaign_value", "cost",
           "cutoff", "networks"]
__version__ = "0.1.0"
