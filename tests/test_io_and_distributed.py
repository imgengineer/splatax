# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for shard_map and vmap of the kernels, K-means memory, compressed PLY files, and packaging."""

from __future__ import annotations

import os
import subprocess
import sys
import tomllib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, PartitionSpec as P
from plyfile import PlyData, PlyElement
from scipy.spatial.distance import cdist

from splatax import ActivatedGaussians, Cameras, Gaussians, RenderConfig, render
from splatax._src.backend import cute_available, pallas_available
from splatax.io import load_ply, load_png, save, save_png, to_bytes
from splatax.io._ply import (
    pack_8888,
    pack_111011,
    pack_rotation,
    sort_centers,
    unpack_8888,
    unpack_111011,
    unpack_rotation,
)
from splatax.io._png import _fit_kmeans, _nearest_centroids
from splatax.losses import fused_l1_ssim_loss


def test_kmeans_memory_bounded_and_png_compression(tmp_path: Path):
    """K-means runs full passes over the data without holding the (B, K, D) differences."""
    rng = np.random.default_rng(12)
    x = rng.standard_normal((2000, 45)).astype(np.float32) * 0.25

    labels, centroids = _fit_kmeans(x, n_clusters=100, max_iter=5, seed=0)
    expected = x[np.random.default_rng(0).choice(2000, size=100, replace=False)]
    for _ in range(5):
        nearest = cdist(x, expected, "cityblock").argmin(axis=1)
        expected = np.stack([x[nearest == i].mean(axis=0) for i in range(100)])
    np.testing.assert_allclose(centroids, expected, atol=1e-5)
    assert labels.dtype == np.uint16
    np.testing.assert_array_equal(labels, cdist(x, expected, "cityblock").argmin(axis=1))

    # 256 rows against 4096 centroids: 4 MB of distances, 189 MB of differences.
    lowered = _nearest_centroids.lower(jnp.asarray(x), jnp.zeros((4096, 45)), 256)
    assert lowered.compile().memory_analysis().temp_size_in_bytes < 16 * 1024 * 1024

    # End-to-end PNG round-trip
    shapes = ((64, 3), (64, 4), (64, 3), (64,), (64, 1, 3), (64, 15, 3))
    gaussians = Gaussians(
        *(jnp.asarray(rng.uniform(-1.0, 1.0, shape), dtype=jnp.float32) for shape in shapes)
    )
    save_png(tmp_path / "png", gaussians)
    restored, extras = load_png(tmp_path / "png")
    assert not extras
    for a, b in zip(jax.tree.leaves(restored), jax.tree.leaves(gaussians), strict=True):
        assert a.shape == b.shape
        assert bool(jnp.all(jnp.isfinite(a)))


def test_morton_maximum_and_empty_exports():
    centers = np.array([[0.0] * 3, [0.5] * 3, [1.0] * 3])
    np.testing.assert_array_equal(sort_centers(centers, np.arange(3)), np.arange(3))
    shapes = ((0, 3), (0, 4), (0, 3), (0,), (0, 1, 3), (0, 15, 3))
    empty = Gaussians(*(jnp.empty(shape) for shape in shapes))
    assert to_bytes(empty, "splat") == b""
    for fmt in ("ply", "ply_compressed"):
        result = to_bytes(empty, fmt)
        assert b"element vertex 0\n" in result and result.endswith(b"end_header\n")


@pytest.mark.parametrize("k_shn", [15, 0])
def test_compressed_ply_export_and_load_roundtrip(tmp_path: Path, k_shn: int):
    """load_ply decodes PlayCanvas/SuperSplat compressed PLY accurately."""
    rng = np.random.default_rng(404 + k_shn)
    n = 300  # Spans 2 chunks (256 + 44)
    means = rng.uniform(-2.0, 2.0, size=(n, 3)).astype(np.float32)
    scales = rng.uniform(-4.0, 0.5, size=(n, 3)).astype(np.float32)
    quats = rng.standard_normal((n, 4)).astype(np.float32)
    quats /= np.linalg.norm(quats, axis=-1, keepdims=True)
    # Keep all opacities above threshold so every splat survives export
    opacities = rng.uniform(-1.5, 3.0, size=(n,)).astype(np.float32)
    sh0 = rng.uniform(-1.0, 1.0, size=(n, 1, 3)).astype(np.float32)
    shN = rng.uniform(-1.5, 1.5, size=(n, k_shn, 3)).astype(np.float32)

    # Bit-level pack/unpack helpers
    u11 = pack_111011(
        np.array([0.0, 0.5, 1.0]), np.array([0.25, 0.5, 0.75]), np.array([1.0, 0.0, 0.5])
    )
    np.testing.assert_allclose(
        unpack_111011(u11),
        np.array([[0.0, 0.25, 1.0], [0.5, 0.5, 0.0], [1.0, 0.75, 0.5]], dtype=np.float32),
        atol=1e-3,
    )
    u8 = pack_8888(np.array([0.2]), np.array([0.4]), np.array([0.6]), np.array([0.8]))
    np.testing.assert_allclose(
        unpack_8888(u8), np.array([[0.2, 0.4, 0.6, 0.8]], np.float32), atol=5e-3
    )
    q_rt = unpack_rotation(pack_rotation(quats))
    dots = np.abs(np.sum(q_rt * quats, axis=-1))
    assert float(dots.min()) > 0.999

    ply_path = tmp_path / f"scene_comp_{k_shn}.ply"
    save(ply_path, Gaussians(means, quats, scales, opacities, sh0, shN), "ply_compressed")
    loaded = load_ply(ply_path)

    # Compressed PLY sorts splats by Morton code
    order = np.asarray(sort_centers(means, np.arange(n)), dtype=np.int64)
    np.testing.assert_allclose(np.asarray(loaded.means), means[order], atol=1e-2)
    np.testing.assert_allclose(np.asarray(loaded.log_scales), scales[order], atol=1e-2)
    q_dots = np.abs(np.sum(np.asarray(loaded.quats) * quats[order], axis=-1))
    assert float(q_dots.min()) > 0.999
    # Opacity quantized to 8-bit sigmoid
    sig_orig = 1.0 / (1.0 + np.exp(-opacities[order]))
    sig_load = 1.0 / (1.0 + np.exp(-np.asarray(loaded.logit_opacities)))
    np.testing.assert_allclose(sig_load, sig_orig, atol=1e-2)
    np.testing.assert_allclose(np.asarray(loaded.sh0), sh0[order], atol=3e-2)
    assert loaded.shN.shape == (n, k_shn, 3)
    if k_shn > 0:
        np.testing.assert_allclose(np.asarray(loaded.shN), shN[order], atol=5e-2)


def _instantgs_ply(n: int) -> tuple[np.ndarray, np.ndarray]:
    # The PLY columns are grouped by color, with a signed code for each of 15 coefficients.
    rest = [(f"f_rest_{i}", "i1") for i in range(45)]
    vertex = np.zeros(
        n,
        dtype=[
            *((name, "f4") for name in "xyz"),
            *((f"f_dc_{i}", "f4") for i in range(3)),
            *rest,
            ("opacity", "f4"),
            *((f"scale_{i}", "f4") for i in range(3)),
            *((f"rot_{i}", "f4") for i in range(4)),
        ],
    )
    vertex["f_dc_2"] = 0.75
    vertex["rot_0"] = 1
    # Column order in the exponent element need not be the same as in the vertex element.
    exponents = np.zeros((n + 31) // 32, dtype=rest[::-1])
    for i in range(45):
        vertex[f"f_rest_{i}"] = np.arange(n) - i
        exponents[f"f_rest_{i}"] = np.arange(len(exponents)) - i % 9
    return vertex, exponents


@pytest.mark.parametrize("n", [0, 32, 35])
def test_load_instantgs_ply(tmp_path: Path, n: int, monkeypatch: pytest.MonkeyPatch):
    # Decoding a new slice in the middle of a block must not reset its exponent index.
    monkeypatch.setattr("splatax.io._ply._ROWS_PER_PART", 19)
    vertex, exponents = _instantgs_ply(n)
    path = tmp_path / "instantgs.ply"
    PlyData(
        [PlyElement.describe(vertex, "vertex"), PlyElement.describe(exponents, "f_rest_exponent")]
    ).write(str(path))
    loaded = load_ply(path)
    row, k, rgb = np.indices((n, 15, 3))
    column = rgb * 15 + k
    expected = (row - column) * 2.0 ** (row // 32 - column % 9)
    assert loaded.shN.dtype == jnp.float32
    np.testing.assert_array_equal(loaded.shN, expected)
    np.testing.assert_array_equal(loaded.sh0[:, 0, 2], vertex["f_dc_2"])


@pytest.mark.parametrize("error", ["missing", "count", "columns", "type", "range"])
def test_invalid_instantgs_ply(tmp_path: Path, error: str):
    vertex, exponents = _instantgs_ply(33)
    if error == "count":
        exponents = exponents[:1]
    elif error == "columns":
        exponents = np.zeros(2, dtype=[("f_rest_0", "i1")])
    elif error == "type":
        exponents = np.zeros(2, dtype=[(f"f_rest_{i}", "u1") for i in range(45)])
    elif error == "range":
        exponents["f_rest_0"][0] = -127
    elements = [PlyElement.describe(vertex, "vertex")]
    if error != "missing":
        elements.append(PlyElement.describe(exponents, "f_rest_exponent"))
    path = tmp_path / "invalid.ply"
    PlyData(elements).write(str(path))
    with pytest.raises(ValueError, match="f_rest_exponent"):
        load_ply(path)


def test_pyproject_portable_dependencies_and_ci_workflow():
    """Linux deps include CUDA 13, others CPU JAX; CuTe DSL is an extra; PyPI metadata & CI present."""
    repo_root = Path(__file__).resolve().parents[1]
    pyproj = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    proj = pyproj["project"]
    core_deps = proj["dependencies"]
    assert any("jax[cuda13]" in d and "sys_platform == 'linux'" in d for d in core_deps)
    assert any(d.startswith("jax>=") and "sys_platform != 'linux'" in d for d in core_deps)
    assert not any("cutlass" in d for d in core_deps)  # proprietary license: never a core dep

    opt = proj["optional-dependencies"]
    assert "ncore" in opt
    assert any(
        "nvidia-cutlass-dsl[cu13]" in d and "sys_platform == 'linux'" in d for d in opt["cute"]
    )
    assert (
        proj.get("authors")
        and proj.get("classifiers")
        and proj.get("urls")
        and proj.get("keywords")
    )

    ci_yml = repo_root / ".github" / "workflows" / "ci.yml"
    assert ci_yml.exists()
    ci_text = ci_yml.read_text(encoding="utf-8")
    assert "ruff check" in ci_text and "pytest" in ci_text and "uv build" in ci_text


def _use_gpu_backend(monkeypatch: pytest.MonkeyPatch, backend: str) -> None:
    """Force ``SPLATAX_BACKEND`` (read on every dispatch), or skip if it is unavailable."""
    available = cute_available() if backend == "cute" else pallas_available()
    if not available:
        pytest.skip(f"{backend} GPU backend required")
    monkeypatch.setenv("SPLATAX_BACKEND", backend)


def _small_scene(seed: int = 9) -> tuple[ActivatedGaussians, Cameras]:
    """32 Gaussians with SH degree 1 seen by 2 cameras at 32x32."""
    N, C = 32, 2
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.PRNGKey(seed), 5)
    quats = jax.random.normal(k2, (N, 4))
    sh = jax.random.uniform(k5, (N, 4, 3), minval=-0.3, maxval=0.3)
    gaussians = ActivatedGaussians(
        means=jax.random.uniform(k1, (N, 3), minval=-0.5, maxval=0.5).at[:, 2].set(3.0),
        quats=quats / jnp.linalg.norm(quats, axis=-1, keepdims=True),
        scales=jax.random.uniform(k3, (N, 3), minval=0.04, maxval=0.08),
        opacities=jax.random.uniform(k4, (N,), minval=0.5, maxval=0.9),
        sh0=sh[:, :1],
        shN=sh[:, 1:],
    )
    K = jnp.array([[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]], dtype=jnp.float32)
    viewmats = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32), (C, 4, 4))
    return gaussians, Cameras(viewmats, jnp.broadcast_to(K, (C, 3, 3)), 32, 32)


def _assert_trees_close(actual, expected) -> None:
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-3, atol=1e-3)


@pytest.mark.gpu
@pytest.mark.parametrize("backend", [pytest.param("cute", marks=pytest.mark.cute), "pallas"])
def test_shard_map_vma_gpu(monkeypatch, backend):
    """GPU kernels support jax.shard_map(check_vma=True) (fwd + bwd).

    Covers ``axis_name`` with every input sharded, and data-parallel training in which the
    Gaussians and the background are identical on every device.
    """
    _use_gpu_backend(monkeypatch, backend)
    gaussians, cameras = _small_scene()
    # check_vma=True is the shard_map default.
    mesh = Mesh(jax.devices(), ("dp",))

    def _loss(gaussians, cameras, axis_name=None):
        return jnp.sum(render(gaussians, cameras, RenderConfig(axis_name=axis_name)).rgb)

    def _dist_step(gaussians, cameras):
        loss, grads = jax.value_and_grad(_loss)(gaussians, cameras, "dp")
        return jax.lax.psum(loss, "dp"), grads

    ref_val, ref_grads = jax.jit(jax.value_and_grad(_loss))(gaussians, cameras)
    s_val, s_grads = jax.jit(
        jax.shard_map(_dist_step, mesh=mesh, in_specs=P("dp"), out_specs=(P(), P("dp")))
    )(gaussians, cameras)
    np.testing.assert_allclose(float(s_val), float(ref_val), rtol=1e-4, atol=1e-4)
    _assert_trees_close(s_grads, ref_grads)

    # Data parallel: replicated Gaussians and one shared background color, sharded cameras
    # and target images, and the fused L1+SSIM loss. The cotangents of the replicated inputs
    # are summed over the devices, which out_specs=P() checks.
    background = jnp.array([0.2, 0.4, 0.6], dtype=jnp.float32)
    targets = jax.random.uniform(jax.random.PRNGKey(3), (2, 32, 32, 3))
    args = (gaussians, background, cameras, targets)
    for config in (RenderConfig(), RenderConfig(method="3dgut")):

        def _dp_loss(gaussians, background, cameras, targets, config=config):
            rgb = render(gaussians, cameras, config, background=background).rgb
            return sum(fused_l1_ssim_loss(r, t) for r, t in zip(rgb, targets, strict=True))

        def _dp_step(*args, loss_fn=_dp_loss):
            loss, grads = jax.value_and_grad(loss_fn, argnums=(0, 1))(*args)
            return jax.lax.psum(loss, "dp"), grads

        ref_val, ref_grads = jax.jit(jax.value_and_grad(_dp_loss, argnums=(0, 1)))(*args)
        d_val, d_grads = jax.jit(
            jax.shard_map(_dp_step, mesh=mesh, in_specs=(P(), P(), P("dp"), P("dp")), out_specs=P())
        )(*args)
        np.testing.assert_allclose(float(d_val), float(ref_val), rtol=1e-4, atol=1e-4)
        assert bool(jnp.any(d_grads[1] != 0)), "the background gradient is not exercised"
        _assert_trees_close(d_grads, ref_grads)


def test_shard_map_vma_jax_cpu():
    """The pure JAX backend supports jax.shard_map(check_vma=True) (fwd + bwd) on 2 devices.

    value_and_grad inside shard_map must match the unsharded computation for
    ``axis_name`` with every input sharded, and for data parallelism over cameras with
    replicated Gaussians and one shared background, whose cotangents are summed over the
    devices (3DGS, 3DGUT and 2DGS). The sparse rasterizer runs with replicated 2D Gaussians
    and a different pixel layout on each device.
    """
    script = """
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, PartitionSpec as P

from splatax import ActivatedGaussians, Cameras, RenderConfig, ops, render

assert len(jax.devices()) == 2
mesh = Mesh(jax.devices(), ("dp",))
V, I = P("dp"), P()

N, C, W, H = 32, 2, 32, 32
k1, k2, k3, k4, k5 = jax.random.split(jax.random.PRNGKey(9), 5)
means = jax.random.uniform(k1, (N, 3), minval=-0.5, maxval=0.5).at[:, 2].set(3.0)
quats = jax.random.normal(k2, (N, 4))
quats = quats / jnp.linalg.norm(quats, axis=-1, keepdims=True)
scales = jax.random.uniform(k3, (N, 3), minval=0.04, maxval=0.08)
opas = jax.random.uniform(k4, (N,), minval=0.5, maxval=0.9)
sh = jax.random.uniform(k5, (N, 4, 3), minval=-0.3, maxval=0.3)
gaussians = ActivatedGaussians(means, quats, scales, opas, sh[:, :1], sh[:, 1:])
# The cameras differ, so a device that renders the wrong camera fails.
vms = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32), (C, 4, 4)).at[1, 0, 3].set(0.05)
Ks = jnp.broadcast_to(
    jnp.array([[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]], dtype=jnp.float32),
    (C, 3, 3),
)
bg = jnp.array([0.2, 0.4, 0.6], dtype=jnp.float32)


def check(loss, args, specs, argnums, ref_loss=None):
    ref_val, ref_grads = jax.jit(jax.value_and_grad(ref_loss or loss, argnums=argnums))(*args)

    def step(*a):
        val, grads = jax.value_and_grad(loss, argnums=argnums)(*a)
        return jax.lax.psum(val, "dp"), grads

    out_specs = (I, tuple(specs[i] for i in argnums))
    val, grads = jax.jit(jax.shard_map(step, mesh=mesh, in_specs=specs, out_specs=out_specs))(*args)
    np.testing.assert_allclose(float(val), float(ref_val), rtol=1e-5)
    for g, rg in zip(jax.tree.leaves(grads), jax.tree.leaves(ref_grads), strict=True):
        rg = np.asarray(rg)
        assert np.any(rg != 0), "gradient not exercised"
        # Two devices sum in another order (f32 rounding); a missing or an extra psum is off
        # by the size of the gradient itself.
        atol = 1e-4 * float(np.abs(rg).max()) + 1e-6
        np.testing.assert_allclose(np.asarray(g), rg, rtol=1e-4, atol=atol)


def loss(gaussians, viewmats, Ks, background=None, config=RenderConfig()):
    cameras = Cameras(viewmats, Ks, W, H)
    return jnp.sum(render(gaussians, cameras, config, background=background).rgb)


# Every input sharded; axis_name exchanges the Gaussians with all_to_all.
check(
    lambda *a: loss(*a, config=RenderConfig(axis_name="dp")),
    (gaussians, vms, Ks),
    (V,) * 3,
    (0,),
    ref_loss=loss,
)

# Data parallelism over cameras: replicated Gaussians and background (out_specs=P()).
for method in ("3dgs", "3dgut", "2dgs"):
    check(
        lambda *a, method=method: loss(*a, config=RenderConfig(method=method)),
        (gaussians, vms, Ks, bg),
        (I, V, V, I),
        (0, 1, 3),
    )

# Sparse: replicated 2D Gaussians, one pixel subset per device. The pixels of both subsets
# fall in the same tiles, so the tile lists have equal shapes and can be stacked and sharded.
Ks48 = jnp.array([[48.0, 0.0, 24.0], [0.0, 48.0, 24.0], [0.0, 0.0, 1.0]], dtype=jnp.float32)
projected = ops.project_3dgs(means, quats, scales, Cameras(vms[:1], Ks48[None], 48, 48))
subsets = []
for pixels in (
    [[10, 12], [20, 25], [30, 31], [40, 42], [24, 24]],
    [[11, 13], [21, 24], [29, 30], [41, 43], [25, 23]],
):
    subset = ops.PixelSubset.create(
        jnp.array(pixels, dtype=jnp.int32), jnp.zeros((5,), dtype=jnp.int32), 1, 48, 48
    )
    subsets.append(
        ops.intersect_tiles_sparse(projected.means2d, projected.radii, projected.depths, subset)
    )
stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *subsets)


def sparse_loss(means2d, conics, colors, opacities, tiles):
    tiles = jax.tree.map(lambda x: x[0], tiles)
    rgb, alpha = ops.rasterize_3dgs(means2d, conics, colors, opacities, tiles)
    return jnp.sum(rgb) + jnp.sum(alpha)


check(
    sparse_loss,
    (projected.means2d, projected.conics, sh[None, :, 0, :] + 0.5, opas[None], stacked),
    (I,) * 4 + (V,),
    (0, 1, 2, 3),
    ref_loss=lambda *a: sum(
        sparse_loss(*a[:4], jax.tree.map(lambda x: x[d : d + 1], a[4])) for d in range(2)
    ),
)
print("JAX_VMA_OK")
"""
    env = os.environ.copy()
    env["JAX_PLATFORMS"] = "cpu"
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=2"
    env["SPLATAX_BACKEND"] = "jax"
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "JAX_VMA_OK" in proc.stdout


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.parametrize("first_call", ["3dgut", "fused_loss"])
def test_cute_shard_map_vma_independent_of_import_order(first_call):
    """CuTe kernel outputs vary over the mesh axis even in the first CuTe call of a process.

    The cutlass_call typing rules are installed once per process, when a kernel module imports
    ``splatax._src.cute._common``. Each case starts a fresh interpreter whose first CuTe kernel
    comes from a module that uses no helper from ``_common``: the 3DGUT projection, whose
    outputs also feed tile intersection, or the fused L1+SSIM loss.
    """
    if not cute_available():
        pytest.skip("cute GPU backend required")
    script = """
import sys

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P

from splatax import ActivatedGaussians, Cameras, RenderConfig, render

mesh = Mesh(jax.devices(), ("dp",))
untyped = []


def check(tree):
    untyped.extend(
        jax.tree_util.keystr(path)
        for path, x in jax.tree_util.tree_leaves_with_path(tree)
        if isinstance(x, jax.Array) and "dp" not in jax.typeof(x).mat.varying
    )


if sys.argv[1] == "3dgut":
    N, C, W, H = 32, 2, 32, 32
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.PRNGKey(9), 5)
    means = jax.random.uniform(k1, (N, 3), minval=-0.5, maxval=0.5).at[:, 2].set(3.0)
    quats = jax.random.normal(k2, (N, 4))
    quats = quats / jnp.linalg.norm(quats, axis=-1, keepdims=True)
    scales = jax.random.uniform(k3, (N, 3), minval=0.04, maxval=0.08)
    opas = jax.random.uniform(k4, (N,), minval=0.5, maxval=0.9)
    sh = jax.random.uniform(k5, (N, 4, 3), minval=-0.3, maxval=0.3)
    vms = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32), (C, 4, 4))
    Ks = jnp.broadcast_to(
        jnp.array([[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]], dtype=jnp.float32),
        (C, 3, 3),
    )
    gaussians = ActivatedGaussians(means, quats, scales, opas, sh[:, :1], sh[:, 1:])
    args = (gaussians, Cameras(vms, Ks, W, H))

    def body(gaussians, cameras):
        out = render(gaussians, cameras, RenderConfig(method="3dgut", info=True))
        check(out)
        return jax.lax.psum(jnp.sum(out.rgb), "dp")

else:
    from splatax._src.cute.fused_loss import fused_loss_and_grad

    k1, k2 = jax.random.split(jax.random.PRNGKey(0))
    args = (jax.random.uniform(k1, (32, 32, 3)), jax.random.uniform(k2, (32, 32, 3)))

    def body(p, t):
        loss, grad = fused_loss_and_grad(p, t)
        check((loss, grad))
        return jax.lax.psum(loss, "dp")


# Every input varies over "dp", so every output must too.
specs = (P("dp"),) * len(args)
jax.make_jaxpr(jax.shard_map(body, mesh=mesh, in_specs=specs, out_specs=P()))(*args)
assert not untyped, f"outputs typed as identical on every device: {untyped}"
print("CUTE_VMA_OK")
"""
    env = os.environ.copy()
    env["SPLATAX_BACKEND"] = "cute"
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    proc = subprocess.run(
        [sys.executable, "-c", script, first_call], env=env, capture_output=True, text=True
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "CUTE_VMA_OK" in proc.stdout


@pytest.mark.gpu
@pytest.mark.parametrize("backend", [pytest.param("cute", marks=pytest.mark.cute), "pallas"])
def test_vmap_value_and_grad_gpu(monkeypatch, backend):
    """GPU kernels support jax.vmap(jax.value_and_grad(...)) for 3DGS and 2DGS."""
    _use_gpu_backend(monkeypatch, backend)
    # Batch elements differ in Gaussians and cameras, so a kernel that mixes them up fails.
    scenes = []
    for b, seed in enumerate((9, 10)):
        gaussians, cameras = _small_scene(seed)
        moved = cameras.viewmats.at[:, 0, 3].set(0.05 * b)
        scenes.append((gaussians, cameras.replace(viewmats=moved)))
    batched = jax.tree.map(lambda *xs: jnp.stack(xs), *scenes)

    for method in ("3dgs", "2dgs"):
        config = RenderConfig(method=method)

        def _loss(gaussians, cameras, config=config):
            return jnp.sum(render(gaussians, cameras, config).rgb)

        vg_fn = jax.value_and_grad(_loss)
        v_val, v_grads = jax.jit(jax.vmap(vg_fn))(*batched)
        for b, scene in enumerate(scenes):
            ref_val, ref_grads = jax.jit(vg_fn)(*scene)
            np.testing.assert_allclose(float(v_val[b]), float(ref_val), rtol=1e-4, atol=1e-4)
            _assert_trees_close(jax.tree.map(lambda x, b=b: x[b], v_grads), ref_grads)
