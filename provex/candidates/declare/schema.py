"""Supported DECLARE template definitions for the internal miner."""

from __future__ import annotations


UNARY_TEMPLATES = (
    "Existence",
    "Absence",
    "Init",
    "End",
)

BINARY_TEMPLATES = (
    "Responded Existence",
    "Response",
    "Precedence",
    "Chain Response",
    "Chain Precedence",
)

SUPPORTED_DECLARE_TEMPLATES = UNARY_TEMPLATES + BINARY_TEMPLATES

__all__ = [
    "BINARY_TEMPLATES",
    "SUPPORTED_DECLARE_TEMPLATES",
    "UNARY_TEMPLATES",
]
