# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Windshield distortion factory helpers."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from ._camera_types import BivariateWindshieldDistortion, ReferencePolynomial

#: Maximum number of coefficients of the horizontal windshield polynomials ``h_poly`` and
#: ``h_poly_inv`` (bivariate, degree at most 2).
MAX_H_POLYNOMIAL_TERMS = 6
#: Maximum number of coefficients of the vertical windshield polynomials ``v_poly`` and
#: ``v_poly_inv`` (bivariate, degree at most 4).
MAX_V_POLYNOMIAL_TERMS = 15


def _compute_poly_order(poly_coeffs: Array) -> int:
    """Return the triangular bivariate polynomial degree for a 1D coefficient vector."""
    arr = jnp.asarray(poly_coeffs)
    if arr.ndim != 1:
        raise ValueError("windshield polynomial coefficients must be 1D")
    term_count = int(arr.size)
    running = 0
    for order in range(term_count):
        running += order + 1
        if running == term_count:
            return order
        if running > term_count:
            break
    raise ValueError(
        "The input length of the windshield distortion coefficients is not "
        "consistent with a triangular bivariate polynomial layout "
        f"(got {term_count} terms; valid sizes: 1, 3, 6, 10, 15, ...)."
    )


def _pad_poly_to_max_terms(poly: Array, max_terms: int, name: str) -> Array:
    arr = jnp.asarray(poly)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D")
    if arr.size > max_terms:
        raise ValueError(f"{name} must have at most {max_terms} coefficients")
    if arr.size == max_terms:
        return arr
    return jnp.concatenate([arr, jnp.zeros(max_terms - arr.size, dtype=arr.dtype)])


def from_components(
    h_poly: Array,
    v_poly: Array,
    h_poly_inv: Array,
    v_poly_inv: Array,
    reference_polynomial: ReferencePolynomial,
) -> BivariateWindshieldDistortion:
    """Pack windshield polynomial components into a :class:`BivariateWindshieldDistortion`.

    Layout: ``[h_poly (6) | v_poly (15) | h_poly_inv (6) | v_poly_inv (15)]``.
    """
    h_poly = jnp.asarray(h_poly)
    v_poly = jnp.asarray(v_poly)
    h_poly_inv = jnp.asarray(h_poly_inv)
    v_poly_inv = jnp.asarray(v_poly_inv)

    h_poly_degree = _compute_poly_order(h_poly)
    v_poly_degree = _compute_poly_order(v_poly)
    h_poly_inv_degree = _compute_poly_order(h_poly_inv)
    v_poly_inv_degree = _compute_poly_order(v_poly_inv)

    if h_poly_degree != h_poly_inv_degree:
        raise ValueError("h_poly and h_poly_inv must have matching triangular degree")
    if v_poly_degree != v_poly_inv_degree:
        raise ValueError("v_poly and v_poly_inv must have matching triangular degree")
    if h_poly_degree > 2:
        raise ValueError("h_poly degree must be <= 2")
    if v_poly_degree > 4:
        raise ValueError("v_poly degree must be <= 4")

    for name, arr in (
        ("v_poly", v_poly),
        ("h_poly_inv", h_poly_inv),
        ("v_poly_inv", v_poly_inv),
    ):
        if arr.dtype != h_poly.dtype:
            raise ValueError(f"{name} has dtype {arr.dtype} but h_poly has {h_poly.dtype}")

    distortion_coeffs = jnp.concatenate(
        [
            _pad_poly_to_max_terms(h_poly, MAX_H_POLYNOMIAL_TERMS, "h_poly"),
            _pad_poly_to_max_terms(v_poly, MAX_V_POLYNOMIAL_TERMS, "v_poly"),
            _pad_poly_to_max_terms(h_poly_inv, MAX_H_POLYNOMIAL_TERMS, "h_poly_inv"),
            _pad_poly_to_max_terms(v_poly_inv, MAX_V_POLYNOMIAL_TERMS, "v_poly_inv"),
        ]
    )
    return BivariateWindshieldDistortion(
        distortion_coeffs,
        int(reference_polynomial),
        h_poly_degree,
        v_poly_degree,
    )


__all__ = [
    "MAX_H_POLYNOMIAL_TERMS",
    "MAX_V_POLYNOMIAL_TERMS",
    "BivariateWindshieldDistortion",
    "from_components",
]
