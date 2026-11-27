"""Shared biological constants and nucleotide helper functions."""

from __future__ import annotations

BASES = ("A", "C", "G", "T")
BASE_TO_IDX = {base: idx for idx, base in enumerate(BASES)}
IDX_TO_BASE = {idx: base for base, idx in BASE_TO_IDX.items()}

CONDITION_TO_IDX = {"down": 0, "up": 1}
IDX_TO_CONDITION = {idx: condition for condition, idx in CONDITION_TO_IDX.items()}


def admissible_alternatives(ref: str) -> list[str]:
    """Return the three alternative alleles allowed by the paper for a reference base."""
    ref = ref.upper()
    if ref not in BASE_TO_IDX:
        raise ValueError(f"Unsupported reference allele: {ref!r}")
    return [base for base in BASES if base != ref]


def alt_index_for_ref(ref: str, alt: str) -> int:
    """Return the index of `alt` inside the reference-dependent three-allele list."""
    return admissible_alternatives(ref).index(alt.upper())
