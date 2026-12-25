# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests covering scene containers, experimental inference renderer, and data utilities."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from PIL import Image

from splatax._src.rendering import inference as gi_fn
from splatax._src.rendering.inference_renderer import GaussianInferenceRenderer
from splatax._src.rendering.types import RenderReturn
from splatax._src.scene.gaussian_scene import GaussianScene
from splatax._src.scene.inference_scene import GaussianInferenceScene
from splatax._src.scene.packing import pack_gaussian_inference_scene
from splatax._src.scene.sh_compression import SHCompressionMode
from splatax.data import _loading as sdata


def _act_tensors(n: int = 3, sh_degree: int = 0):
    means = jnp.broadcast_to(jnp.array([[0.0, 0.0, 3.0]], jnp.float32), (n, 3)).copy()
    quats = jnp.broadcast_to(jnp.array([[1.0, 0.0, 0.0, 0.0]], jnp.float32), (n, 4)).copy()
    scales = jnp.full((n, 3), 0.1, dtype=jnp.float32)
    opacities = jnp.full((n,), 0.8, dtype=jnp.float32)
    if sh_degree == -1:
        colors = jnp.full((n, 3), 0.5, dtype=jnp.float32)
    else:
        colors = jnp.zeros((n, (sh_degree + 1) ** 2, 3), dtype=jnp.float32)
    return means, quats, scales, opacities, colors


def _raw_splats(n: int = 3, sh_degree: int = 0) -> dict[str, jax.Array]:
    out = {
        "means": jnp.zeros((n, 3), dtype=jnp.float32),
        "quats": jnp.tile(jnp.array([[1.0, 0.0, 0.0, 0.0]], jnp.float32), (n, 1)),
        "scales": jnp.full((n, 3), -2.0, dtype=jnp.float32),
        "opacities": jnp.zeros((n,), dtype=jnp.float32),
    }
    if sh_degree >= 0:
        out["sh0"] = jnp.zeros((n, 1, 3), dtype=jnp.float32)
        out["shN"] = jnp.zeros((n, (sh_degree + 1) ** 2 - 1, 3), dtype=jnp.float32)
    return out


# ---------------------------------------------------------------------------
# pack_gaussian_inference_scene & GaussianInferenceScene & GaussianScene
# ---------------------------------------------------------------------------


def test_pack_and_gaussian_inference_scene_paths():
    m, q, s, o, c0 = _act_tensors(3, 0)
    _, _, _, _, crgb = _act_tensors(3, -1)
    _, _, _, _, c3 = _act_tensors(3, 3)

    # pack_gaussian_inference_scene validation + RGB / SH0 / SH3 paths.
    with pytest.raises(TypeError, match="sh_degree must be an int"):
        pack_gaussian_inference_scene(m, q, s, o, c0, True, SHCompressionMode.NONE)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sh_degree must be one of"):
        pack_gaussian_inference_scene(m, q, s, o, c0, 5, SHCompressionMode.NONE)
    with pytest.raises(TypeError, match="SHCompressionMode"):
        pack_gaussian_inference_scene(m, q, s, o, c0, 0, "none")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="requires sh_degree=3"):
        pack_gaussian_inference_scene(m, q, s, o, c0, 0, SHCompressionMode.PACKED_32B)
    with pytest.raises(TypeError, match="must be a jax.Array"):
        pack_gaussian_inference_scene(
            np.zeros((3, 3), np.float32), q, s, o, c0, 0, SHCompressionMode.NONE
        )  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="dtype float32"):
        pack_gaussian_inference_scene(m.astype(jnp.float16), q, s, o, c0, 0, SHCompressionMode.NONE)
    with pytest.raises(ValueError, match="2D shape"):
        pack_gaussian_inference_scene(m[None], q, s, o, c0, 0, SHCompressionMode.NONE)
    with pytest.raises(ValueError, match="dim 1 must be 3"):
        pack_gaussian_inference_scene(jnp.zeros((3, 2)), q, s, o, c0, 0, SHCompressionMode.NONE)
    with pytest.raises(ValueError, match="requires colors shape"):
        pack_gaussian_inference_scene(m, q, s, o, crgb, 0, SHCompressionMode.NONE)

    mp_rgb, qso_rgb, cp_rgb = pack_gaussian_inference_scene(
        m, q, s, o, crgb, -1, SHCompressionMode.NONE
    )
    assert mp_rgb.shape == (3, 3) and qso_rgb.shape == (3, 8) and cp_rgb.shape == (3, 4)
    mp0, qso0, cp0 = pack_gaussian_inference_scene(m, q, s, o, c0, 0, SHCompressionMode.NONE)
    assert cp0.shape == (3, 1, 3) and cp0.dtype == jnp.float32

    # Empty scene errors & put / get lifecycle.
    empty = GaussianInferenceScene("empty")
    with pytest.raises(RuntimeError, match="released"):
        empty.get(0)
    comp0 = {
        "means_planar": mp0,
        "qso_packed": qso0,
        "colors_packed": cp0,
        "sh_degree": 0,
        "sh_compression_mode": SHCompressionMode.NONE,
    }
    with pytest.raises(ValueError, match="must not be empty"):
        empty.put("", comp0)
    empty.put("part_a", comp0)
    with pytest.raises(ValueError, match="already present"):
        empty.put("part_a", comp0)
    with pytest.raises(ValueError, match="sh_degree mismatch"):
        empty.put(
            "part_b",
            {**comp0, "colors_packed": cp_rgb, "sh_degree": -1},
        )
    empty.put("part_b", comp0)
    assert empty.num_gaussians == 6
    assert empty.get(1)["name"] == "part_b"
    assert empty.get("part_a")["index"] == 0
    with pytest.raises(KeyError):
        empty.get(5)
    with pytest.raises(KeyError):
        empty.get("missing")

    # sh_compression_mode mismatch on non-empty SH3 scene.
    s3_none = GaussianInferenceScene.from_gaussian_tensors(
        m, q, s, o, c3, sh_degree=3, sh_compression="none", id="s3"
    )
    _, _, cp3_32 = pack_gaussian_inference_scene(m, q, s, o, c3, 3, SHCompressionMode.PACKED_32B)
    with pytest.raises(ValueError, match="sh_compression_mode mismatch"):
        s3_none.put(
            "other",
            {
                "means_planar": s3_none.means_planar,
                "qso_packed": s3_none.qso_packed,
                "colors_packed": cp3_32,
                "sh_degree": 3,
                "sh_compression_mode": SHCompressionMode.PACKED_32B,
            },
        )

    # _validate_packed_component branches.
    val = GaussianInferenceScene._validate_packed_component
    with pytest.raises(TypeError, match="jax.Array"):
        val(np.zeros((3, 3), np.float32), qso0, cp0, 0, SHCompressionMode.NONE)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="means_planar must have shape"):
        val(jnp.zeros((2, 3)), qso0, cp0, 0, SHCompressionMode.NONE)
    with pytest.raises(ValueError, match="qso_packed must have shape"):
        val(mp0, jnp.zeros((3, 4), jnp.float16), cp0, 0, SHCompressionMode.NONE)
    with pytest.raises(ValueError, match="must match"):
        val(jnp.zeros((3, 2)), qso0, cp0, 0, SHCompressionMode.NONE)
    with pytest.raises(ValueError, match="colors_packed.shape"):
        val(mp0, qso0, jnp.zeros((2, 1, 3)), 0, SHCompressionMode.NONE)
    with pytest.raises(TypeError, match="means_planar must have dtype"):
        val(mp0.astype(jnp.float16), qso0, cp0, 0, SHCompressionMode.NONE)
    with pytest.raises(TypeError, match="qso_packed must have dtype"):
        val(mp0, qso0.astype(jnp.float32), cp0, 0, SHCompressionMode.NONE)
    with pytest.raises(TypeError, match="SHCompressionMode"):
        val(mp0, qso0, cp0, 0, "none")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="requires sh_degree=3"):
        val(mp0, qso0, cp0, 0, SHCompressionMode.PACKED_32B)
    with pytest.raises(ValueError, match="sh_degree must be one of"):
        val(mp0, qso0, cp0, 9, SHCompressionMode.NONE)
    with pytest.raises(ValueError, match="colors_packed must have shape"):
        val(mp0, qso0, jnp.zeros((3, 4, 3)), 0, SHCompressionMode.NONE)
    with pytest.raises(TypeError, match="colors_packed must have dtype"):
        val(mp0, qso0, cp0.astype(jnp.float16), 0, SHCompressionMode.NONE)

    # from_gaussian_scene validation and fallback variants.
    gs = GaussianScene.from_splats(_raw_splats(2, 0), "a")
    gs.put("b", _raw_splats(2, 0))
    with pytest.raises(ValueError, match="multi-component"):
        GaussianInferenceScene.from_gaussian_scene(gs, id="inf")
    with pytest.raises(ValueError, match="features"):
        GaussianInferenceScene.from_gaussian_scene(
            SimpleNamespace(splats={**_raw_splats(2, 0), "features": jnp.zeros((2, 4))}), id="inf"
        )
    bad_raw = {**_raw_splats(2, 0), "scales": jnp.full((2, 3), 100.0)}
    with pytest.raises(ValueError, match="NaN or Inf"):
        GaussianInferenceScene.from_gaussian_scene(SimpleNamespace(splats=bad_raw), id="inf")
    rgb_scene = GaussianInferenceScene.from_gaussian_scene(
        SimpleNamespace(splats={**_raw_splats(2, -1), "colors": jnp.full((2, 3), 0.5)}), id="rgb"
    )
    assert rgb_scene.sh_degree == -1
    sh0_only = {k: v for k, v in _raw_splats(2, 0).items() if k != "shN"}
    with pytest.warns(UserWarning, match="degrading to SH degree 0"):
        assert (
            GaussianInferenceScene.from_gaussian_scene(
                SimpleNamespace(splats=sh0_only), id="s0"
            ).sh_degree
            == 0
        )
    with pytest.raises(ValueError, match="must contain 'colors' or 'sh0'"):
        GaussianInferenceScene.from_gaussian_scene(
            SimpleNamespace(splats=_raw_splats(2, -1)), id="nc"
        )
    with pytest.raises(ValueError, match="perfect square"):
        GaussianInferenceScene.from_gaussian_scene(
            SimpleNamespace(splats={**_raw_splats(2, -1), "colors": jnp.zeros((2, 3, 3))}), id="nsq"
        )

    # _build & _check_activation_contract & _check_fp16_range branches (incl. >10 elements).
    with pytest.raises(ValueError, match="sh_compression must be"):
        GaussianInferenceScene.from_gaussian_tensors(m, q, s, o, c0, 0, "bad", id="x")
    with pytest.raises(ValueError, match="means must have shape"):
        GaussianInferenceScene.from_gaussian_tensors(
            jnp.zeros((3, 2)), q, s, o, c0, 0, "none", id="x"
        )
    with pytest.raises(ValueError, match="3-D"):
        GaussianInferenceScene.from_gaussian_tensors(m, q, s, o, crgb, 0, "none", id="x")
    with pytest.raises(ValueError, match="colors.shape"):
        GaussianInferenceScene.from_gaussian_tensors(m, q, s, o, c3, 0, "none", id="x")
    with pytest.raises(ValueError, match="2-D"):
        GaussianInferenceScene.from_gaussian_tensors(m, q, s, o, c0, None, "none", id="x")
    with pytest.raises(ValueError, match="requires sh_degree=3"):
        GaussianInferenceScene.from_gaussian_tensors(m, q, s, o, c0, 0, "16b", id="x")

    m12, q12, s12, o12, c12 = _act_tensors(12, 0)
    with pytest.raises(ValueError, match="36 total"):
        GaussianInferenceScene.from_gaussian_tensors(
            jnp.full_like(m12, jnp.nan), q12, s12, o12, c12, 0, "none", id="x"
        )
    with pytest.raises(ValueError, match="non-positive"):
        GaussianInferenceScene.from_gaussian_tensors(m12, q12, -s12, o12, c12, 0, "none", id="x")
    with pytest.raises(ValueError, match="outside"):
        GaussianInferenceScene.from_gaussian_tensors(
            m12, q12, s12, jnp.full_like(o12, 1.5), c12, 0, "none", id="x"
        )
    with pytest.raises(ValueError, match="unit-norm"):
        GaussianInferenceScene.from_gaussian_tensors(
            m12, q12 * 2.0, s12, o12, c12, 0, "none", id="x"
        )
    with pytest.warns(RuntimeWarning, match="fp16 clamping"):
        GaussianInferenceScene.from_gaussian_tensors(
            m, q, jnp.full_like(s, 1e5), o, c0, 0, "none", id="clamp"
        )
    from splatax._src.scene.inference_scene import _check_fp16_range

    warns: list = []
    _check_fp16_range(jnp.array([jnp.inf, jnp.nan]), "x", 65504.0, warns)
    assert warns and warns[0][4] == 2

    # GaussianScene validation branches.
    empty_gs = GaussianScene("e")
    assert empty_gs.num_gaussians() == 0
    with pytest.raises(ValueError, match="from_splats requires"):
        GaussianScene.from_splats({}, "e")
    raw_ok = _raw_splats(2, 0)
    for mut, pattern in (
        (lambda sc: sc.splats.pop("scales"), "missing required"),
        (lambda sc: sc.splats.__setitem__("quats", jnp.zeros((3, 4))), "every splat array"),
        (lambda sc: sc.signal.__setitem__("sig", jnp.zeros((3, 1))), "every signal array"),
        (
            lambda sc: setattr(sc, "component_index", jnp.zeros((3,), jnp.int32)),
            "component_index shape",
        ),
        (lambda sc: sc.component_names.clear(), "component_names"),
        (lambda sc: setattr(sc, "component_index", jnp.array([-1, 0], jnp.int32)), "non-negative"),
        (
            lambda sc: setattr(sc, "component_index", jnp.array([0, 9], jnp.int32)),
            "unknown component",
        ),
    ):
        sc = GaussianScene.from_splats(dict(raw_ok), "ok")
        mut(sc)
        with pytest.raises(ValueError, match=pattern):
            sc.validate()
    sc_ok = GaussianScene.from_splats(dict(raw_ok), "ok")
    with pytest.raises(KeyError):
        sc_ok.get(5)
    with pytest.raises(KeyError):
        sc_ok.get("nope")


# ---------------------------------------------------------------------------
# experimental.render.functional.gaussian_inference & GaussianInferenceRenderer
# ---------------------------------------------------------------------------


def test_experimental_inference_functional_and_renderer(monkeypatch):
    m, q, s, o, crgb = _act_tensors(3, -1)
    _, _, _, _, c0 = _act_tensors(3, 0)
    _, _, _, _, c3 = _act_tensors(3, 3)
    vm = jnp.eye(4, dtype=jnp.float32)
    K = jnp.array([[20.0, 0.0, 8.0], [0.0, 20.0, 8.0], [0.0, 0.0, 1.0]], dtype=jnp.float32)

    s_rgb = GaussianInferenceScene.from_gaussian_tensors(m, q, s, o, crgb, None, "none", id="r")
    s_0 = GaussianInferenceScene.from_gaussian_tensors(m, q, s, o, c0, 0, "none", id="s0")
    s_32 = GaussianInferenceScene.from_gaussian_tensors(m, q, s, o, c3, 3, "32b", id="s32")
    assert (
        gi_fn._unpack_inference_scene(
            s_rgb.means_planar, s_rgb.qso_packed, s_rgb.colors_packed, -1, SHCompressionMode.NONE
        )[5]
        is None
    )
    assert (
        gi_fn._unpack_inference_scene(
            s_0.means_planar, s_0.qso_packed, s_0.colors_packed, 0, SHCompressionMode.NONE
        )[5]
        == 0
    )
    assert (
        gi_fn._unpack_inference_scene(
            s_32.means_planar, s_32.qso_packed, s_32.colors_packed, 3, SHCompressionMode.PACKED_32B
        )[5]
        == 3
    )
    with pytest.raises(ValueError, match="Unsupported sh_degree"):
        gi_fn._unpack_inference_scene(
            s_0.means_planar, s_0.qso_packed, s_0.colors_packed, 7, SHCompressionMode.NONE
        )

    assert [
        gi_fn._resolve_color_mode(-1, SHCompressionMode.NONE),
        gi_fn._resolve_color_mode(1, SHCompressionMode.NONE),
        gi_fn._resolve_color_mode(3, SHCompressionMode.NONE),
        gi_fn._resolve_color_mode(3, SHCompressionMode.PACKED_32B),
        gi_fn._resolve_color_mode(3, SHCompressionMode.PACKED_16B),
    ] == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError, match="Unsupported"):
        gi_fn._resolve_color_mode(9, SHCompressionMode.NONE)

    # Validation branches in rasterize_gaussian_inference_scene.
    with pytest.raises(TypeError, match="GaussianInferenceScene"):
        gi_fn.rasterize_gaussian_inference_scene("bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="released"):
        gi_fn.rasterize_gaussian_inference_scene(GaussianInferenceScene("empty"))
    for bad_kw in (
        {"sh_degree": 0},
        {"backgrounds": jnp.zeros((1, 3))},
        {"packed": True},
        {"unknown_arg": 1},
        {"render_mode": "RGB+D"},
        {"camera_model": "fisheye"},
        {"tile_size": 4},
    ):
        with pytest.raises(TypeError):
            gi_fn._validate_inference_request(bad_kw)
    with pytest.raises(ValueError, match="height"):
        gi_fn.rasterize_gaussian_inference_scene(s_0, viewmat=vm, K=K, width=8, height=0)
    with pytest.raises(ValueError, match="width"):
        gi_fn.rasterize_gaussian_inference_scene(s_0, viewmat=vm, K=K, width=0, height=8)
    with pytest.raises(RuntimeError, match="out.frame"):
        gi_fn._validate_out_buffer(RenderReturn(frame=jnp.zeros((1, 4, 8, 3)), metadata={}), 8, 8)
    with pytest.raises(RuntimeError, match="alpha"):
        gi_fn._validate_out_buffer(
            RenderReturn(
                frame=jnp.zeros((1, 8, 8, 3)), metadata={"alpha": jnp.zeros((1, 4, 8, 1))}
            ),
            8,
            8,
        )
    out_buf = RenderReturn(
        frame=jnp.zeros((1, 8, 8, 3), dtype=jnp.float32),
        metadata={"alpha": jnp.zeros((1, 8, 8, 1), dtype=jnp.float32)},
    )
    ret = gi_fn.rasterize_gaussian_inference_scene(
        s_0, out=out_buf, viewmat=vm, K=K, width=8, height=8, tile_size=8
    )
    assert ret is out_buf and "alpha" in ret.metadata

    # Exercise _infer_gpu_pipeline wiring for both pallas and cute stubs (tile_size 8 and 16).
    def fake_proj_sh(*a, **kw):
        del a, kw
        return (
            jnp.ones((1, 3, 2), jnp.int32),
            jnp.ones((1, 3, 2), jnp.float32),
            jnp.ones((1, 3), jnp.float32),
            jnp.ones((1, 3, 3), jnp.float32),
            jnp.ones((1, 3), jnp.float32),
            jnp.ones((1, 3, 3), jnp.float32),
        )

    fake_p = types.ModuleType("splatax._src.pallas.inference_fused")
    fake_p.infer_proj_sh_pallas = fake_proj_sh
    fake_p.infer_rasterize_macro16_pallas = lambda *a, **kw: jnp.zeros((1, 8, 8, 4), jnp.float16)
    fake_p.infer_rasterize_rgbt_f16_pallas = lambda *a, **kw: jnp.zeros((1, 8, 8, 4), jnp.float16)
    fake_c = types.ModuleType("splatax._src.cute.inference_fused")
    fake_c.infer_proj_sh_cute = fake_proj_sh
    fake_c.infer_rasterize_macro16_cute = lambda *a, **kw: jnp.zeros((1, 8, 8, 4), jnp.float16)
    fake_c.infer_rasterize_rgbt_f16_cute = lambda *a, **kw: jnp.zeros((1, 8, 8, 4), jnp.float16)
    fake_c_isect = types.ModuleType("splatax._src.cute.isect")
    fake_c_isect.should_use_inline_meta_3dgs_cute = lambda *a, **kw: False
    for module in ("inference_fused", "_inference_proj"):
        monkeypatch.setitem(sys.modules, f"splatax._src.pallas.{module}", fake_p)
        monkeypatch.setitem(sys.modules, f"splatax._src.cute.{module}", fake_c)
    monkeypatch.setitem(sys.modules, "splatax._src.cute.isect", fake_c_isect)
    monkeypatch.setattr(
        gi_fn,
        "intersect_tiles",
        lambda *a, **kw: (
            None,
            jnp.zeros((1,), jnp.int32),
            jnp.zeros((1,), jnp.int32),
            jnp.array([1]),
            jnp.array([1]),
            jnp.array([False]),
        ),
    )
    monkeypatch.setattr(
        gi_fn, "encode_tile_offsets", lambda *a, **kw: jnp.zeros((1, 1, 1), jnp.int32)
    )
    monkeypatch.setattr(
        gi_fn,
        "rasterize_3dgs",
        lambda *a, **kw: (jnp.zeros((1, 8, 8, 3)), jnp.zeros((1, 8, 8, 1))),
    )
    r8, _, _ = gi_fn._infer_gpu_pipeline(
        s_32.means_planar,
        s_32.qso_packed,
        s_32.colors_packed,
        vm,
        K,
        8,
        8,
        3,
        3,
        8,
        0.01,
        100.0,
        0.0,
        0.3,
        SHCompressionMode.PACKED_32B,
        None,
        backend="pallas",
        output_rgbt_f16=True,
    )
    r16_f16, _, _ = gi_fn._infer_gpu_pipeline(
        s_0.means_planar,
        s_0.qso_packed,
        s_0.colors_packed,
        vm,
        K,
        8,
        8,
        0,
        0,
        16,
        0.01,
        100.0,
        0.0,
        0.3,
        SHCompressionMode.NONE,
        jnp.zeros((3,)),
        backend="cute",
        output_rgbt_f16=True,
    )
    (r16_rgb, _), _, _ = gi_fn._infer_gpu_pipeline(
        s_0.means_planar,
        s_0.qso_packed,
        s_0.colors_packed,
        vm,
        K,
        8,
        8,
        0,
        0,
        16,
        0.01,
        100.0,
        0.0,
        0.3,
        SHCompressionMode.NONE,
        None,
        backend="cute",
        output_rgbt_f16=False,
    )
    assert (
        r8.shape == (1, 8, 8, 4) and r16_f16.shape == (1, 8, 8, 4) and r16_rgb.shape == (1, 8, 8, 3)
    )

    # Stateful GaussianInferenceRenderer validation, out buffer reuse, and cache eviction.
    with pytest.raises(TypeError, match="GaussianInferenceScene"):
        GaussianInferenceRenderer("bad")
    with pytest.raises(ValueError, match="released"):
        GaussianInferenceRenderer(GaussianInferenceScene("empty"))
    with pytest.raises(ValueError, match="tile_size"):
        GaussianInferenceRenderer(s_0, tile_size=4)
    rend = GaussianInferenceRenderer(s_0, tile_size=8)
    rend._jit_cache_maxsize = 1
    with pytest.raises(TypeError, match="does not support"):
        rend.render(viewmat=vm, K=K, width=8, height=8, packed=True)
    with pytest.raises(TypeError, match="unexpected keyword"):
        rend.render(viewmat=vm, K=K, width=8, height=8, bogus=1)
    with pytest.raises(ValueError, match="tile_size"):
        rend.render(viewmat=vm, K=K, width=8, height=8, tile_size=4)
    with pytest.raises(RuntimeError, match="out.frame"):
        rend.render(
            viewmat=vm, K=K, width=8, height=8, out=RenderReturn(jnp.zeros((1, 8, 8, 3)), {})
        )
    out_h4 = RenderReturn(frame=jnp.zeros((1, 8, 8, 4), dtype=jnp.float16), metadata={})
    assert rend.render(viewmat=vm, K=K, width=8, height=8, out=out_h4) is out_h4
    rend.render(viewmat=vm, K=K, width=16, height=8)
    assert len(rend._jit_cache) == 1
    s_0.num_gaussians += 1
    with pytest.raises(RuntimeError, match="mutated"):
        rend.render(viewmat=vm, K=K, width=8, height=8)
    rend.release()
    with pytest.raises(RuntimeError, match="released"):
        rend.render(viewmat=vm, K=K, width=8, height=8)


# ---------------------------------------------------------------------------
# splatax.data
# ---------------------------------------------------------------------------


def test_data_helpers_and_simulated_pinned_transfer(tmp_path, monkeypatch):
    img_path = tmp_path / "img.png"
    Image.fromarray(np.full((6, 8, 3), 128, dtype=np.uint8)).save(img_path)
    cam = sdata.ColmapCamera(np.eye(4, dtype=np.float32), 10.0, 10.0, 2.0, 2.0, 4, 4)
    fr = sdata.Frame(image_path=img_path, camera=cam)
    assert fr.load_rgb().shape == (4, 4, 3)

    mapx, mapy = np.meshgrid(np.arange(6, dtype=np.float32), np.arange(6, dtype=np.float32))
    fr_u = sdata.Frame(image_path=img_path, camera=cam, undistort_maps=(mapx, mapy, None))
    assert fr_u.load_rgb().shape == (4, 4, 3)

    assert sdata.resolve_cache_images("auto", 100, auto_max_bytes=200) is True
    with pytest.raises(ValueError, match="cache_images"):
        sdata.resolve_cache_images("maybe", 100)  # type: ignore[arg-type]
    assert sdata.parse_cache_images_arg(True) is True
    assert sdata.parse_cache_images_arg("no") is False
    assert sdata.parse_cache_images_arg("yes") is True
    assert sdata.parse_cache_images_arg("auto") == "auto"
    with pytest.raises(ValueError, match="Invalid --cache-images"):
        sdata.parse_cache_images_arg("wat")

    assert sdata.preload_frames_rgb([]) == []
    assert len(sdata.preload_frames_rgb([fr], num_workers=1)) == 1
    ds_src = sdata._FrameRgbDataSource([fr], include_index=True)
    assert len(ds_src) == 1 and ds_src[0][0] == 0

    closed = {"n": 0}
    sdata.close_dataloader_iterator(None)
    sdata.close_dataloader_iterator(
        SimpleNamespace(_closed=True, close=lambda: closed.__setitem__("n", 99))
    )
    sdata.close_dataloader_iterator(
        SimpleNamespace(_closed=False, close=lambda: closed.__setitem__("n", closed["n"] + 1))
    )
    assert closed["n"] == 1

    with pytest.raises(ValueError, match="non-empty"):
        sdata.image_dataset([])
    assert len(list(sdata.image_dataset([fr], steps=1, cache_images=True, worker_count=0))) == 1
    assert len(list(sdata.image_dataset([fr], steps=1, cache_images=False, worker_count=0))) == 1

    # Simulated GPU sharding branches for pinned_host_sharding / transfer / prefetch / preload.
    monkeypatch.setattr(sdata.jax.sharding, "Mesh", lambda devs, axes: ("mesh", axes))
    monkeypatch.setattr(
        sdata.jax,
        "NamedSharding",
        lambda mesh, pspec, memory_kind="device": SimpleNamespace(memory_kind=memory_kind),
    )
    fake_gpu = SimpleNamespace(platform="gpu")
    pin_s, dev_s = sdata.pinned_host_sharding(fake_gpu)
    assert pin_s.memory_kind == "pinned_host" and dev_s.memory_kind == "device"
    monkeypatch.setattr(
        sdata.jax, "NamedSharding", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("x"))
    )
    assert sdata.pinned_host_sharding(fake_gpu) == (None, None)

    cpu_sharding = jax.devices()[0]
    monkeypatch.setattr(
        sdata, "pinned_host_sharding", lambda dev=None: (cpu_sharding, cpu_sharding)
    )
    monkeypatch.setattr(sdata.jax, "device_put", lambda x, s=None: jnp.asarray(x))
    monkeypatch.setattr(sdata.jax, "jit", lambda fn, **kw: fn)
    xfer = sdata.make_u8_to_f32_transfer()
    assert xfer(np.zeros((2, 2, 3), dtype=np.uint8)).shape == (1, 2, 2, 3)
    assert (
        len(
            list(
                sdata.prefetch_to_device(
                    [(0, np.zeros((2, 2, 3), np.uint8)), (1, np.ones((2, 2, 3), np.uint8))]
                )
            )
        )
        == 2
    )
    assert len(sdata.preload_frames_rgb([fr], num_workers=1, pin_memory=True)) == 1


def test_sensors_cameras_functional_extras():
    from splatax.sensors import (
        DynamicPose,
        NoExternalDistortion,
        OpenCVPinholeProjection,
        Pose,
        ShutterType,
        _cameras as scam,
    )

    pts2 = jnp.array([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32)
    for st in (
        ShutterType.GLOBAL,
        ShutterType.ROLLING_TOP_TO_BOTTOM,
        ShutterType.ROLLING_BOTTOM_TO_TOP,
        ShutterType.ROLLING_LEFT_TO_RIGHT,
        ShutterType.ROLLING_RIGHT_TO_LEFT,
    ):
        rt = scam.relative_frame_times(pts2, (16, 16), st)
        assert rt.shape == (2,)
    x = jnp.array([0.1, -0.2], dtype=jnp.float32)
    y = jnp.array([0.3, 0.4], dtype=jnp.float32)
    c15 = jnp.arange(1, 16, dtype=jnp.float32) * 0.01
    for order in range(5):
        assert scam._eval_poly_2d(x, y, c15, order).shape == (2,)
    proj = OpenCVPinholeProjection(
        focal_length=jnp.array([16.0, 16.0], dtype=jnp.float32),
        principal_point=jnp.array([8.0, 8.0], dtype=jnp.float32),
        radial_coeffs=jnp.zeros((6,), dtype=jnp.float32),
        tangential_coeffs=jnp.zeros((2,), dtype=jnp.float32),
        thin_prism_coeffs=jnp.zeros((4,), dtype=jnp.float32),
        resolution=(16, 16),
    )
    ext = NoExternalDistortion()
    p0 = Pose(
        translation=jnp.zeros((3,), dtype=jnp.float32),
        rotation=jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32),
    )
    dp = DynamicPose(start_pose=p0, end_pose=p0)
    wpts = jnp.array([[0.0, 0.0, 2.0], [0.0, 0.0, -1.0]], dtype=jnp.float32)
    mp = scam.project_world_points_mean_pose(
        wpts,
        proj,
        ext,
        (16, 16),
        dp,
        start_timestamp_us=10,
        end_timestamp_us=30,
        return_T_sensor_world=True,
        return_valid_flag=True,
        return_valid_indices=True,
        return_timestamps=True,
    )
    assert (
        mp.T_sensor_world is not None and mp.valid_flag is not None and mp.timestamps_us is not None
    )
    assert bool(mp.valid_flag[0]) is True and bool(mp.valid_flag[1]) is False
    wr = scam.image_points_to_world_rays_static_pose(
        pts2,
        proj,
        ext,
        p0,
        timestamp_us=42,
        return_T_sensor_world=True,
        return_timestamps=True,
    )
    assert (
        wr.world_rays.shape == (2, 6)
        and wr.T_sensor_world is not None
        and int(wr.timestamps_us[0]) == 42
    )
