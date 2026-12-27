# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the kernels that end a training step."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from splatax._src.constants import SH_C0
from splatax._src.numerics import _f32_to_bf16_sr

_N, _NUM_GAUSSIANS, _K, _SLOT = 400, 290, 3, 1
_ADAM = {"b1": 0.9, "b2": 0.999, "eps": 1e-15}
_SIZE = {"scale_x": 40.0, "scale_y": 32.0, "inv_max_wh": 1 / 80}


def _kernel(backend: str):
    if backend == "pallas":
        from splatax._src.pallas._adam_tail import selective_adam_trainer_tail_pallas as kernel
    else:
        from splatax._src.cute._adam_tail import selective_adam_trainer_tail_cute as kernel
    return kernel


def _bits(rows: np.ndarray) -> np.ndarray:
    """One int32 per 32 rows."""
    padded = np.zeros(-(-rows.size // 32) * 32, dtype=np.bool_)
    padded[: rows.size] = rows
    return np.packbits(padded.reshape(-1, 32), axis=-1, bitorder="little").view(np.int32)[:, 0]


def _expected(params, grads, exp_avgs, exp_avg_sqs, args: dict) -> tuple:
    """The results of the kernels in double precision, without those of ``pending``."""
    is_active = np.arange(_N) < args["n_active"]
    is_visible = is_active & np.all(args["radii"] > 0, axis=-1)
    g = [np.asarray(x, dtype=np.float64) for x in grads]
    if args["sh_colors"] is not None:
        g[4] = g[4] * (args["sh_colors"] > 0).reshape(g[4].shape)
    color_grads = g[4]
    if args["sh_colors"] is not None or args["sh_grad_masked"]:
        g[4] = SH_C0 * color_grads
    scales, opacities = args["scales_act"], args["opacities_act"]
    if scales is None:
        scales = np.exp(np.float64(params[1]))
    if opacities is None:
        opacities = 1 / (1 + np.exp(-np.float64(params[3])))
    g[1] = (g[1] + args["scale_reg"] / (3 * args["n_active"])) * scales
    g[3] = (g[3] + args["opacity_reg"] / args["n_active"]) * opacities * (1 - opacities)

    new: tuple[list, list, list] = ([], [], [])
    for i, old in enumerate(zip(params, exp_avgs, exp_avg_sqs, strict=True)):
        p, m, v = (np.asarray(x, dtype=np.float64) for x in old)
        is_dense = args[{1: "scale_reg", 3: "opacity_reg"}.get(i, "none")] > 0
        rows = is_active if is_dense else is_visible
        if (args["projection_updated"] and i in (1, 2)) or (args["means_updated"] and i == 0):
            rows = np.zeros(_N, dtype=np.bool_)
        m = args["b1"] * m + (1 - args["b1"]) * g[i]
        v = args["b2"] * v + (1 - args["b2"]) * g[i] ** 2
        p = p - args["lrs"][i] * m / (np.sqrt(v) + args["eps"])
        rows = rows.reshape(-1, *[1] * (p.ndim - 1))
        for group, x, y in zip(new, (p, m, v), old, strict=True):
            group.append(np.where(rows, x, y))

    grad2d, count, radii_stat = args["grad2d"], args["count"], args["radii_stat"]
    if args["fuse_stats"]:
        norms = np.linalg.norm(args["raw_2d"] * [args["scale_x"], args["scale_y"]], axis=-1)
        grad2d, count = grad2d + is_visible * norms, count + is_visible
        if args["need_radii_stat"]:
            radii = args["radii"].max(axis=-1) * args["inv_max_wh"]
            radii_stat = np.where(is_visible, np.maximum(radii_stat, radii), radii_stat)
    return (*new, grad2d, count, radii_stat), color_grads, is_visible


_CASES = {
    "default strategy": dict(
        vis_words=True, sh_grad_masked=True, projection_updated=True, pending=True
    ),
    "updated means": dict(
        vis_words=True,
        sh_grad_masked=True,
        projection_updated=True,
        means_updated=True,
        pending=True,
    ),
    "updated means and regularization": dict(
        opacity_reg=5.0, projection_updated=True, means_updated=True, need_radii_stat=True
    ),
    "largest radii": dict(vis_words=True, need_radii_stat=True, sh_grad_masked=True, pending=True),
    "regularization": dict(
        fuse_stats=False, scale_reg=20.0, opacity_reg=5.0, sh_colors=True, pending=True
    ),
    "opacity regularization": dict(
        fuse_stats=False, opacity_reg=5.0, projection_updated=True, vis_words=True
    ),
    "without padding": dict(is_bucketed=False, sh_colors=True, pending=True),
    "activated values": dict(activated=True, is_bucketed=False),
}


@pytest.mark.gpu
@pytest.mark.parametrize("is_compact", [False, True], ids=["float32", "bfloat16"])
@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("pallas", marks=pytest.mark.pallas),
        pytest.param("cute", marks=pytest.mark.cute),
    ],
)
def test_kernels_match_the_reference(backend, case, is_compact):
    """Rows of padding, Gaussians that are not visible, and a block of 32 rows without any."""
    options = {"is_bucketed": True, "fuse_stats": True, "means_updated": False, **_CASES[case]}
    if options["means_updated"] and backend == "cute":
        pytest.skip("CuTe updates the means at the end of the step")
    rng = np.random.default_rng(len(case))
    shapes = ((_N, 3), (_N, 3), (_N, 4), (_N,), (_N, 1, 3))

    def normal(shape: tuple[int, ...], scale: float = 1.0) -> np.ndarray:
        return (scale * rng.standard_normal(shape)).astype(np.float32)

    params, grads, exp_avgs = ([normal(s, x) for s in shapes] for x in (1.0, 0.1, 0.05))
    exp_avg_sqs = [normal(s, 0.1) ** 2 for s in shapes]
    if is_compact:
        exp_avgs, exp_avg_sqs = (
            [np.asarray(jnp.asarray(x, jnp.bfloat16)) for x in moments]
            for moments in (exp_avgs, exp_avg_sqs)
        )
    radii = rng.integers(0, 5, size=(_N, 2)).astype(np.int32)
    radii[32:64] = 0
    args = {
        "radii": radii,
        "raw_2d": normal((_N, 2), 0.1),
        "grad2d": normal((_N,)) ** 2,
        "count": normal((_N,)) ** 2,
        "radii_stat": 0.01 * normal((_N,)) ** 2,
        "n_active": np.int32(_NUM_GAUSSIANS if options["is_bucketed"] else _N),
        "lrs": np.array([1e-3, 5e-3, 1e-2, 5e-2, 2.5e-3, 1e-4], dtype=np.float32),
        "need_radii_stat": False,
        "sh_grad_masked": False,
        "projection_updated": False,
        "scale_reg": 0.0,
        "opacity_reg": 0.0,
        **_ADAM,
        **_SIZE,
        **options,
    }
    if args.pop("activated", False):
        # The kernels should use these values, which here do not fit the parameters.
        args |= {"scales_act": normal((_N, 3)) ** 2, "opacities_act": rng.random(_N, np.float32)}
    else:
        args |= {"scales_act": None, "opacities_act": None}
    args["sh_colors"] = normal((_N, 3)) if options.get("sh_colors") else None
    is_active = np.arange(_N) < args["n_active"]
    words = _bits(is_active & np.all(radii > 0, axis=-1)) if args.pop("vis_words", False) else None
    pending = None
    if args.pop("pending", False):
        old_grads = jnp.asarray(normal((_K, 1, _N, 3)), jnp.bfloat16)
        old_bits = rng.integers(-(2**31), 2**31, size=(_K, 1, -(-_N // 32))).astype(np.int32)
        pending = (old_grads, jnp.asarray(old_bits), jnp.int32(_SLOT))

    groups = (params, grads, exp_avgs, exp_avg_sqs)
    expected, color_grads, is_visible = _expected(*groups, {**args, "none": 0.0})
    params, grads, *moments = (tuple(map(jnp.asarray, group)) for group in groups)
    if args.pop("means_updated"):
        grads = (None, *grads[1:])
    got = _kernel(backend)(
        params,
        grads,
        *moments,
        **{k: jnp.asarray(x) if isinstance(x, np.ndarray) else x for k, x in args.items()},
        vis_words=None if words is None else jnp.asarray(words),
        pending=pending,
        rounding_seed=jnp.int32(7),
    )
    assert 0.2 < is_visible.mean() < 0.8
    old = (params, exp_avgs, exp_avg_sqs, args["grad2d"], args["count"], args["radii_stat"])
    for i, group in enumerate(zip(got[:6], expected, old, strict=True)):
        for x, y, before in zip(*map(jax.tree.leaves, group), strict=True):
            assert x.dtype == before.dtype
            np.testing.assert_array_equal(x[~is_active], before[~is_active])
            if x.dtype == jnp.bfloat16:
                # The kernels round as JAX, unless their results are close to the next step.
                want = jnp.asarray(y, jnp.float32)
                want = want.astype(x.dtype) if i == 1 else _f32_to_bf16_sr(want, jnp.int32(7))
                assert np.mean(x == want) > 0.97
                x, y = x.astype(np.float32), want.astype(np.float32)
                np.testing.assert_allclose(x, y, rtol=2**-7)
            else:
                np.testing.assert_allclose(x, y, rtol=2e-5, atol=1e-6)
    if pending is None:
        assert got[6] is None
        return
    new_grads, new_bits = got[6]
    np.testing.assert_array_equal(new_bits[_SLOT, 0], _bits(is_visible))
    np.testing.assert_allclose(
        new_grads[_SLOT, 0, is_visible].astype(np.float32), color_grads[is_visible, 0], rtol=2**-8
    )
    others = np.arange(_K) != _SLOT
    np.testing.assert_array_equal(new_bits[others], old_bits[others])
    np.testing.assert_array_equal(new_grads[others], old_grads[others])
    unseen = _SLOT, 0, ~is_visible
    np.testing.assert_array_equal(new_grads[unseen], old_grads[unseen])
