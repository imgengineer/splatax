# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""P3 tests: variable-length distributed collectives, multi-process CLI, cutlass vmap/shard_map, K-means memory, compressed PLY reload, and packaging."""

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
from jax.sharding import PartitionSpec as P
from scipy.spatial.distance import cdist

from splatax import (
    PngCompression,
    export_splats,
    fused_l1_ssim_loss,
    load_ply_to_splats,
    rasterization,
    rasterization_2dgs,
)
from splatax._ops import _cute_available, _pallas_available
from splatax.compression.png_compression import _fit_kmeans, _nearest_centroids
from splatax.distributed import cli, create_device_mesh
from splatax.exporter import (
    pack_8888,
    pack_111011,
    pack_rotation,
    sort_centers,
    unpack_8888,
    unpack_111011,
    unpack_rotation,
)


def _mp_cli_worker(local_rank: int, world_rank: int, world_size: int, out_dir: str) -> None:
    p = Path(out_dir) / f"rank_{world_rank}.txt"
    p.write_text(f"{local_rank},{world_rank},{world_size}\n", encoding="utf-8")


def test_variable_length_all_to_all_tensor_list_fwd_and_bwd():
    """Differentiable variable-length all_to_all_tensor_list across 2 devices with unequal splits."""
    script = """
import jax
import jax.numpy as jnp
from splatax.distributed import all_to_all_tensor_list

assert len(jax.devices()) == 2

# Rank 0 has [1, 2, 3, 4] with splits=[3, 1] -> sends [1,2,3] to r0, [4] to r1
# Rank 1 has [5, 6, 7, 8] with splits=[1, 3] -> sends [5] to r0, [6,7,8] to r1
# Expected on Rank 0: [1, 2, 3, 5] (4 elems); on Rank 1: [4, 6, 7, 8] (4 elems)
x_sh = jnp.array([
    [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]],
    [[5.0, 50.0], [6.0, 60.0], [7.0, 70.0], [8.0, 80.0]],
], dtype=jnp.float32)
y_sh = jnp.array([[100.0, 200.0, 300.0, 400.0], [500.0, 600.0, 700.0, 800.0]], dtype=jnp.float32)
splits_sh = jnp.array([[3, 1], [1, 3]], dtype=jnp.int32)
weights_sh = jnp.array([
    [1.0, 2.0, 3.0, 4.0],
    [5.0, 6.0, 7.0, 8.0],
], dtype=jnp.float32)

def step(x, y, sp, w):
    def _loss(x_, y_):
        out_x, out_y = all_to_all_tensor_list(
            2, [x_, y_], sp, axis_name="dp", max_chunk=3, output_size=4
        )
        return jnp.sum(out_x * w[:, None]) + jnp.sum(out_y * w), (out_x, out_y)
    (l, (ox, oy)), (gx, gy) = jax.value_and_grad(_loss, argnums=(0, 1), has_aux=True)(x, y)
    return ox, oy, gx, gy

ox, oy, gx, gy = jax.pmap(step, axis_name="dp")(x_sh, y_sh, splits_sh, weights_sh)

# Check exact forward values
assert jnp.allclose(ox[0, :, 0], jnp.array([1.0, 2.0, 3.0, 5.0]))
assert jnp.allclose(ox[1, :, 0], jnp.array([4.0, 6.0, 7.0, 8.0]))
assert jnp.allclose(oy[0], jnp.array([100.0, 200.0, 300.0, 500.0]))
assert jnp.allclose(oy[1], jnp.array([400.0, 600.0, 700.0, 800.0]))

# Check exact backward gradients routed back to sender positions!
# Rank 0 inputs [0,1,2] went to r0 slots [0,1,2] (weights 1,2,3); input [3] went to r1 slot [0] (weight 5)
assert jnp.allclose(gy[0], jnp.array([1.0, 2.0, 3.0, 5.0]))
# Rank 1 input [0] went to r0 slot [3] (weight 4); inputs [1,2,3] went to r1 slots [1,2,3] (weights 6,7,8)
assert jnp.allclose(gy[1], jnp.array([4.0, 6.0, 7.0, 8.0]))
assert jnp.allclose(gx[0, :, 0], jnp.array([1.0, 2.0, 3.0, 5.0]))
assert jnp.allclose(gx[1, :, 0], jnp.array([4.0, 6.0, 7.0, 8.0]))

def exchange(x, splits):
    return all_to_all_tensor_list(
        2, [x], splits, axis_name="dp", max_chunk=1, output_size=4
    )[0]

try:
    jax.pmap(exchange, axis_name="dp")(x_sh[:, :3], jnp.array([[2,1],[2,1]]))
except ValueError as exc:
    assert "max_chunk" in str(exc)
else:
    raise AssertionError("Expected capacity check")

empty = x_sh[:, :0]
zero = jnp.zeros((2,2), jnp.int32)
out = jax.pmap(exchange, axis_name="dp")(empty, zero)
assert out.shape == (2,4,2) and not out.any()
def mixed(x, splits):
    return all_to_all_tensor_list(
        2, [x, x.astype(jnp.int32)], splits, axis_name="dp", output_size=4
    )
for out in jax.pmap(mixed, axis_name="dp")(empty, zero):
    assert out.shape == (2,4,2) and not out.any()
print("VAR_A2A_OK")
"""
    env = os.environ.copy()
    env["JAX_PLATFORMS"] = "cpu"
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=2"
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "VAR_A2A_OK" in proc.stdout


def test_distributed_meta_n_cameras_matches_global_cameras():
    """distributed=True must set meta['n_cameras'] == meta['radii'].shape[0] == C_global."""
    script = """
import jax
import jax.numpy as jnp
from splatax import rasterization

assert len(jax.devices()) == 2
key = jax.random.PRNGKey(7)
N, C, W, H = 32, 4, 32, 32
k1, k2, k3, k4, k5 = jax.random.split(key, 5)
means = jax.random.uniform(k1, (N, 3), minval=-0.5, maxval=0.5).at[:, 2].set(3.0)
quats = jax.random.normal(k2, (N, 4))
quats = quats / jnp.linalg.norm(quats, axis=-1, keepdims=True)
scales = jax.random.uniform(k3, (N, 3), minval=0.04, maxval=0.08)
opas = jax.random.uniform(k4, (N,), minval=0.5, maxval=0.9)
colors = jax.random.uniform(k5, (N, 3), minval=0.1, maxval=0.9)
vms = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32), (C, 4, 4))
Ks = jnp.broadcast_to(jnp.array([[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]], dtype=jnp.float32), (C, 3, 3))

def run_rank(m, q, s, o, c, vm, K):
    rgb, alp, meta = rasterization(
        m, q, s, o, c, vm, K, W, H, packed=False, distributed=True, distributed_axis_name="dp"
    )
    assert meta["n_cameras"] == 4, f"Expected global n_cameras=4, got {meta['n_cameras']}"
    assert meta["n_local_cameras"] == 2
    assert meta["world_size"] == 2
    assert meta["radii"].shape[0] == meta["n_cameras"]
    assert meta["means2d"].shape[0] == meta["n_cameras"]
    return rgb

out = jax.pmap(run_rank, axis_name="dp")(
    means.reshape(2, N // 2, 3),
    quats.reshape(2, N // 2, 4),
    scales.reshape(2, N // 2, 3),
    opas.reshape(2, N // 2),
    colors.reshape(2, N // 2, 3),
    vms.reshape(2, C // 2, 4, 4),
    Ks.reshape(2, C // 2, 3, 3),
)
assert out.shape == (2, 2, H, W, 3)
print("META_NCAM_OK")
"""
    env = os.environ.copy()
    env["JAX_PLATFORMS"] = "cpu"
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=2"
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "META_NCAM_OK" in proc.stdout


def test_distributed_cli_multiprocess_spawn(tmp_path: Path):
    """cli(..., num_processes=2, spawn=True) spawns 2 real JAX distributed processes."""
    script = f"""
import os
os.environ["JAX_PLATFORMS"] = "cpu"
from pathlib import Path
from splatax.distributed import cli

def worker(local_rank, world_rank, world_size, out_dir):
    (Path(out_dir) / f"rank_{{world_rank}}.txt").write_text(f"{{local_rank}},{{world_rank}},{{world_size}}")

if __name__ == "__main__":
    ok = cli(worker, {str(tmp_path)!r}, num_processes=2, spawn=True)
    assert ok
"""
    script_path = tmp_path / "run_mp_cli.py"
    script_path.write_text(script, encoding="utf-8")
    env = os.environ.copy()
    env["JAX_PLATFORMS"] = "cpu"
    proc = subprocess.run(
        [sys.executable, str(script_path)], env=env, capture_output=True, text=True, timeout=60
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert (tmp_path / "rank_0.txt").read_text().strip() == "0,0,2"
    assert (tmp_path / "rank_1.txt").read_text().strip() == "0,1,2"

    # Single-process passthrough also works cleanly
    seen = []
    assert cli(lambda lr, wr, ws, a: seen.append((lr, wr, ws, a)), "payload") is True
    assert len(seen) == 1 and seen[0][3] == "payload"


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

    # End-to-end PngCompression round-trip
    n_sq = 64  # 8x8
    splats = {
        "means": jnp.asarray(rng.uniform(-1.0, 1.0, (n_sq, 3)), dtype=jnp.float32),
        "scales": jnp.asarray(rng.uniform(-3.0, -0.5, (n_sq, 3)), dtype=jnp.float32),
        "quats": jnp.asarray(rng.standard_normal((n_sq, 4)), dtype=jnp.float32),
        "opacities": jnp.asarray(rng.uniform(-2.0, 2.0, (n_sq,)), dtype=jnp.float32),
        "sh0": jnp.asarray(rng.uniform(-1.0, 1.0, (n_sq, 1, 3)), dtype=jnp.float32),
        "shN": jnp.asarray(rng.uniform(-0.3, 0.3, (n_sq, 15, 3)), dtype=jnp.float32),
    }
    comp_dir = tmp_path / "png_comp"
    comp = PngCompression(use_sort=True, verbose=False)
    comp.compress(str(comp_dir), splats)
    restored = comp.decompress(str(comp_dir))
    for k, v in splats.items():
        assert restored[k].shape == v.shape
        assert bool(jnp.all(jnp.isfinite(restored[k])))


def test_morton_maximum_and_empty_exports():
    centers = np.array([[0.0] * 3, [0.5] * 3, [1.0] * 3])
    np.testing.assert_array_equal(sort_centers(centers, np.arange(3)), np.arange(3))
    empty = (
        np.empty((0, 3)),
        np.empty((0, 3)),
        np.empty((0, 4)),
        np.empty(0),
        np.empty((0, 1, 3)),
        np.empty((0, 15, 3)),
    )
    assert export_splats(*empty, format="splat") == b""
    for fmt in ("ply", "ply_compressed"):
        result = export_splats(*empty, format=fmt)
        assert b"element vertex 0\n" in result and result.endswith(b"end_header\n")


@pytest.mark.parametrize("k_shn", [15, 0])
def test_compressed_ply_export_and_load_roundtrip(tmp_path: Path, k_shn: int):
    """load_ply_to_splats decodes PlayCanvas/SuperSplat compressed PLY accurately."""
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
    export_splats(
        means=means,
        scales=scales,
        quats=quats,
        opacities=opacities,
        sh0=sh0,
        shN=shN,
        format="ply_compressed",
        save_to=str(ply_path),
    )
    loaded = load_ply_to_splats(str(ply_path))

    # Compressed PLY sorts splats by Morton code
    order = np.asarray(sort_centers(means, np.arange(n)), dtype=np.int64)
    np.testing.assert_allclose(np.asarray(loaded["means"]), means[order], atol=1e-2)
    np.testing.assert_allclose(np.asarray(loaded["scales"]), scales[order], atol=1e-2)
    q_dots = np.abs(np.sum(np.asarray(loaded["quats"]) * quats[order], axis=-1))
    assert float(q_dots.min()) > 0.999
    # Opacity quantized to 8-bit sigmoid
    sig_orig = 1.0 / (1.0 + np.exp(-opacities[order]))
    sig_load = 1.0 / (1.0 + np.exp(-np.asarray(loaded["opacities"])))
    np.testing.assert_allclose(sig_load, sig_orig, atol=1e-2)
    np.testing.assert_allclose(np.asarray(loaded["sh0"]), sh0[order], atol=3e-2)
    assert loaded["shN"].shape == (n, k_shn, 3)
    if k_shn > 0:
        np.testing.assert_allclose(np.asarray(loaded["shN"]), shN[order], atol=5e-2)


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
    available = _cute_available() if backend == "cute" else _pallas_available()
    if not available:
        pytest.skip(f"{backend} GPU backend required")
    monkeypatch.setenv("SPLATAX_BACKEND", backend)


def _small_scene(seed: int = 9) -> tuple[jax.Array, ...]:
    """32 Gaussians with SH degree 1 seen by 2 cameras at 32x32."""
    N, C = 32, 2
    key = jax.random.PRNGKey(seed)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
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
    return means, quats, scales, opas, sh, vms, Ks


@pytest.mark.gpu
@pytest.mark.parametrize("backend", [pytest.param("cute", marks=pytest.mark.cute), "pallas"])
def test_shard_map_vma_gpu(monkeypatch, backend):
    """GPU kernels support jax.shard_map(check_vma=True) (fwd + bwd).

    Covers ``distributed=True`` with every input sharded, and data-parallel training in which
    the Gaussians and the background are identical on every device.
    """
    _use_gpu_backend(monkeypatch, backend)
    means, quats, scales, opas, sh, vms, Ks = _small_scene()
    W, H = 32, 32

    def _ref_loss(m, q, s, o, c, vm, K):
        return jnp.sum(rasterization(m, q, s, o, c, vm, K, W, H, sh_degree=1, packed=False)[0])

    ref_val, ref_grads = jax.jit(jax.value_and_grad(_ref_loss, argnums=(0, 1, 2, 3, 4)))(
        means, quats, scales, opas, sh, vms, Ks
    )

    # check_vma=True is the shard_map default.
    mesh = create_device_mesh("dp")

    def _dist_step(m, q, s, o, c, vm, K):
        loss, grads = jax.value_and_grad(
            lambda m_, q_, s_, o_, c_: jnp.sum(
                rasterization(
                    m_,
                    q_,
                    s_,
                    o_,
                    c_,
                    vm,
                    K,
                    W,
                    H,
                    sh_degree=1,
                    packed=False,
                    distributed=True,
                    distributed_axis_name="dp",
                )[0]
            ),
            argnums=(0, 1, 2, 3, 4),
        )(m, q, s, o, c)
        return jax.lax.psum(loss, "dp"), grads

    @jax.jit
    def _sharded(m, q, s, o, c, vm, K):
        return jax.shard_map(
            _dist_step,
            mesh=mesh,
            in_specs=(P("dp"), P("dp"), P("dp"), P("dp"), P("dp"), P("dp"), P("dp")),
            out_specs=(P(), (P("dp"), P("dp"), P("dp"), P("dp"), P("dp"))),
        )(m, q, s, o, c, vm, K)

    s_val, s_grads = _sharded(means, quats, scales, opas, sh, vms, Ks)
    np.testing.assert_allclose(float(s_val), float(ref_val), rtol=1e-4, atol=1e-4)
    for sg, rg in zip(s_grads, ref_grads, strict=True):
        np.testing.assert_allclose(np.asarray(sg), np.asarray(rg), rtol=1e-3, atol=1e-3)

    # Data parallel: replicated Gaussians and one shared background color, sharded cameras
    # and target images, and the fused L1+SSIM loss. The cotangents of the replicated inputs
    # are summed over the devices, which out_specs=P() checks.
    bg = jnp.array([0.2, 0.4, 0.6], dtype=jnp.float32)
    targets = jax.random.uniform(jax.random.PRNGKey(3), (vms.shape[0], H, W, 3))
    dp_args = (means, quats, scales, opas, sh, bg, vms, Ks, targets)
    argnums = (0, 1, 2, 3, 4, 5)
    for eval3d in (False, True):

        def _dp_loss(m, q, s, o, c, b, vm, K, t, eval3d=eval3d):
            renders = rasterization(
                m,
                q,
                s,
                o,
                c,
                vm,
                K,
                W,
                H,
                sh_degree=1,
                packed=False,
                backgrounds=b,
                with_ut=eval3d,
                with_eval3d=eval3d,
            )[0]
            return sum(fused_l1_ssim_loss(r, t_) for r, t_ in zip(renders, t, strict=True))

        def _dp_step(*args, loss_fn=_dp_loss):
            loss, grads = jax.value_and_grad(loss_fn, argnums=argnums)(*args)
            return jax.lax.psum(loss, "dp"), grads

        dp_ref_val, dp_ref_grads = jax.jit(jax.value_and_grad(_dp_loss, argnums=argnums))(*dp_args)
        d_val, d_grads = jax.jit(
            jax.shard_map(
                _dp_step,
                mesh=mesh,
                in_specs=(P(),) * 6 + (P("dp"),) * 3,
                out_specs=(P(), (P(),) * 6),
            )
        )(*dp_args)
        np.testing.assert_allclose(float(d_val), float(dp_ref_val), rtol=1e-4, atol=1e-4)
        assert bool(jnp.any(d_grads[5] != 0)), "the background gradient is not exercised"
        for dg, rg in zip(d_grads, dp_ref_grads, strict=True):
            np.testing.assert_allclose(np.asarray(dg), np.asarray(rg), rtol=1e-3, atol=1e-3)


def test_shard_map_vma_jax_cpu():
    """The pure JAX backend supports jax.shard_map(check_vma=True) (fwd + bwd) on 2 devices.

    value_and_grad inside shard_map must match the unsharded computation for
    ``distributed=True`` with every input sharded, and for data parallelism over cameras with
    replicated Gaussians and one shared background, whose cotangents are summed over the
    devices (3DGS, Eval3D and 2DGS). The sparse rasterizer runs with replicated 2D Gaussians
    and a different pixel layout on each device.
    """
    script = """
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

from splatax import rasterization, rasterization_2dgs
from splatax._ops import (
    build_sparse_tile_layout,
    fully_fused_projection,
    isect_tiles_sparse,
    rasterize_to_pixels_sparse,
)
from splatax.distributed import create_device_mesh

assert len(jax.devices()) == 2
mesh = create_device_mesh("dp")
V, I = P("dp"), P()

N, C, W, H = 32, 2, 32, 32
k1, k2, k3, k4, k5 = jax.random.split(jax.random.PRNGKey(9), 5)
means = jax.random.uniform(k1, (N, 3), minval=-0.5, maxval=0.5).at[:, 2].set(3.0)
quats = jax.random.normal(k2, (N, 4))
quats = quats / jnp.linalg.norm(quats, axis=-1, keepdims=True)
scales = jax.random.uniform(k3, (N, 3), minval=0.04, maxval=0.08)
opas = jax.random.uniform(k4, (N,), minval=0.5, maxval=0.9)
sh = jax.random.uniform(k5, (N, 4, 3), minval=-0.3, maxval=0.3)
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
    for g, rg in zip(grads, ref_grads, strict=True):
        rg = np.asarray(rg)
        assert np.any(rg != 0), "gradient not exercised"
        # Two devices sum in another order (f32 rounding); a missing or an extra psum is off
        # by the size of the gradient itself.
        atol = 1e-4 * float(np.abs(rg).max()) + 1e-6
        np.testing.assert_allclose(np.asarray(g), rg, rtol=1e-4, atol=atol)


def render(m, q, s, o, c, vm, K, **kw):
    return rasterization(m, q, s, o, c, vm, K, W, H, sh_degree=1, packed=False, **kw)[0]


# Every input sharded; distributed=True exchanges the Gaussians with all_to_all.
check(
    lambda *a: jnp.sum(render(*a, distributed=True, distributed_axis_name="dp")),
    (means, quats, scales, opas, sh, vms, Ks),
    (V,) * 7,
    (0, 1, 2, 3, 4),
    ref_loss=lambda *a: jnp.sum(render(*a)),
)

# Data parallelism over cameras: replicated Gaussians and background (out_specs=P()).
dp_args = (means, quats, scales, opas, sh, bg, vms, Ks)
dp_specs = (I,) * 6 + (V, V)
for kw in ({}, {"with_ut": True, "with_eval3d": True}):
    check(
        lambda m, q, s, o, c, b, vm, K, kw=kw: jnp.sum(
            render(m, q, s, o, c, vm, K, backgrounds=b, **kw)
        ),
        dp_args,
        dp_specs,
        (0, 1, 2, 3, 4, 5, 6),
    )
check(
    lambda m, q, s, o, c, b, vm, K: jnp.sum(
        rasterization_2dgs(m, q, s, o, c, vm, K, W, H, sh_degree=1, packed=False, backgrounds=b)[0]
    ),
    dp_args,
    dp_specs,
    (0, 1, 2, 3, 4, 5, 6),
)

# Sparse: replicated 2D Gaussians, one pixel layout per device. The pixels of both layouts
# fall in the same tiles, so the layouts have equal shapes and can be stacked and sharded.
Ks48 = jnp.array([[48.0, 0.0, 24.0], [0.0, 48.0, 24.0], [0.0, 0.0, 1.0]], dtype=jnp.float32)
radii, m2d, depths, con, _ = fully_fused_projection(
    means, None, quats, scales, vms[:1], Ks48[None], 48, 48
)
img_ids = jnp.zeros((5,), dtype=jnp.int32)
layouts = []
for pix in (
    [[10, 12], [20, 25], [30, 31], [40, 42], [24, 24]],
    [[11, 13], [21, 24], [29, 30], [41, 43], [25, 23]],
):
    active, tile_mask, tpm, tpc, pmap = build_sparse_tile_layout(
        jnp.array(pix, dtype=jnp.int32), img_ids, 1, 16, 3, 3
    )
    offsets, fids = isect_tiles_sparse(m2d, radii, depths, tile_mask, active, 1, 16, 3, 3)
    layouts.append((active, offsets, fids, tpm, tpc, pmap))
stacked = tuple(jnp.stack(xs) for xs in zip(*layouts, strict=True))


def sparse_loss(m, c, col, o, *layout):
    rgb, alpha = rasterize_to_pixels_sparse(
        m, c, col, o, img_ids, *(x[0] for x in layout), 48, 48, 16, 3, 3
    )
    return jnp.sum(rgb) + jnp.sum(alpha)


check(
    sparse_loss,
    (m2d, con, sh[None, :, 0, :] + 0.5, opas[None], *stacked),
    (I,) * 4 + (V,) * 6,
    (0, 1, 2, 3),
    ref_loss=lambda *a: sum(sparse_loss(*a[:4], *(x[d : d + 1] for x in a[4:])) for d in range(2)),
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
    ``splatax.kernels._common``. Each case starts a fresh interpreter whose first CuTe kernel
    comes from a module that uses no helper from ``_common``: the 3DGUT projection, whose
    outputs also feed tile intersection, or the fused L1+SSIM loss.
    """
    if not _cute_available():
        pytest.skip("cute GPU backend required")
    script = """
import sys

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from splatax import rasterization
from splatax.distributed import create_device_mesh

mesh = create_device_mesh("dp")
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
    args = (means, quats, scales, opas, sh, vms, Ks)

    def body(*a):
        rgb, alpha, meta = rasterization(
            *a, W, H, sh_degree=1, packed=False, with_ut=True, with_eval3d=True
        )
        check((rgb, alpha, meta))
        return jax.lax.psum(jnp.sum(rgb), "dp")

else:
    from splatax.kernels.fused_loss import fused_loss_and_grad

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
    W, H = 32, 32
    # Batch elements differ in Gaussians and cameras, so a kernel that mixes them up fails.
    scenes = []
    for b, seed in enumerate((9, 10)):
        means, quats, scales, opas, sh, vms, Ks = _small_scene(seed)
        scenes.append((means, quats, scales, opas, sh, vms.at[:, 0, 3].set(0.05 * b), Ks))
    batched = [jnp.stack(xs) for xs in zip(*scenes, strict=True)]

    def _loss_3d(m, q, s, o, c, vm, K):
        return jnp.sum(rasterization(m, q, s, o, c, vm, K, W, H, sh_degree=1, packed=False)[0])

    def _loss_2d(m, q, s, o, c, vm, K):
        return jnp.sum(rasterization_2dgs(m, q, s, o, c, vm, K, W, H, sh_degree=1, packed=False)[0])

    for loss in (_loss_3d, _loss_2d):
        vg_fn = jax.value_and_grad(loss, argnums=(0, 1, 2, 3, 4))
        v_val, v_grads = jax.jit(jax.vmap(vg_fn))(*batched)
        for b, scene in enumerate(scenes):
            ref_val, ref_grads = jax.jit(vg_fn)(*scene)
            np.testing.assert_allclose(float(v_val[b]), float(ref_val), rtol=1e-4, atol=1e-4)
            for vg, rg in zip(v_grads, ref_grads, strict=True):
                np.testing.assert_allclose(np.asarray(vg[b]), np.asarray(rg), rtol=1e-3, atol=1e-3)
