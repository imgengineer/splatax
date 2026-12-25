# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Reproducible GPU/CPU throughput benchmark suite for splatax.

Reproduces the README microbenchmarks, end-to-end ``Trainer`` step latencies,
and zero-unpack compressed inference FPS (``none`` / ``32b`` / ``16b``,
``tile_size=16`` and HiGS two-level ``tile_size=8``), outputting both Markdown
tables and optional JSON reports.

Usage:
    # Quick sanity benchmark (~10s)
    uv run python examples/benchmarks/bench_throughput.py --quick

    # Repeat the same workloads on the same idle device before and after a change
    uv run python examples/benchmarks/bench_throughput.py --quick --output-json /tmp/before.json
    uv run python examples/benchmarks/bench_throughput.py --quick --baseline /tmp/before.json

    # Full README-scale benchmark (300k/1M Gaussians @ 720p/1080p)
    uv run python examples/benchmarks/bench_throughput.py --output-json results/bench_throughput.json
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import time
from itertools import cycle
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from splatax._src.backend import cute_available, pallas_available
from splatax._src.ops.intersection import encode_tile_offsets, intersect_tiles
from splatax._src.ops.projection import project_3dgs, spherical_harmonics
from splatax._src.ops.rasterization import rasterize_3dgs
from splatax._src.rendering.inference_renderer import GaussianInferenceRenderer
from splatax._src.scene.inference_scene import GaussianInferenceScene
from splatax.losses import fused_l1_ssim_loss
from splatax.train import TrainConfig, Trainer, create_splats_from_points


@contextlib.contextmanager
def _use_backend(name: str):
    prev = os.environ.get("SPLATAX_BACKEND")
    os.environ["SPLATAX_BACKEND"] = name
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("SPLATAX_BACKEND", None)
        else:
            os.environ["SPLATAX_BACKEND"] = prev


def _time_fn(fn, *, warmup: int = 3, iters: int = 10) -> dict[str, float]:
    for _ in range(warmup):
        out = fn()
        jax.block_until_ready(out)
    times_ms: list[float] = []
    # Fail if a steady-state iteration would trace another JAX program.
    with jax.no_tracing(warmup > 0):
        for _ in range(iters):
            t0 = time.perf_counter()
            out = fn()
            jax.block_until_ready(out)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "min_ms": float(np.min(arr)),
        "median_ms": float(np.median(arr)),
        "mean_ms": float(np.mean(arr)),
    }


def _make_random_scene(n: int, width: int, height: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    means = jnp.asarray(rng.uniform(-1.5, 1.5, size=(n, 3)), dtype=jnp.float32)
    means = means.at[:, 2].set(jnp.asarray(rng.uniform(2.0, 6.0, size=(n,)), dtype=jnp.float32))
    quats = jnp.asarray(rng.standard_normal((n, 4)), dtype=jnp.float32)
    quats = quats / jnp.maximum(jnp.linalg.norm(quats, axis=-1, keepdims=True), 1e-8)
    scales = jnp.asarray(rng.uniform(0.01, 0.04, size=(n, 3)), dtype=jnp.float32)
    opacities = jnp.asarray(rng.uniform(0.2, 0.95, size=(n,)), dtype=jnp.float32)
    sh = jnp.asarray(rng.uniform(-0.2, 0.2, size=(n, 16, 3)), dtype=jnp.float32)
    sh = sh.at[:, 0, :].set(jnp.asarray(rng.uniform(0.1, 0.9, size=(n, 3)), dtype=jnp.float32))
    viewmat = jnp.eye(4, dtype=jnp.float32)[None]
    focal = 0.8 * float(width)
    K = jnp.array(
        [[[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]]],
        dtype=jnp.float32,
    )
    target = jnp.asarray(rng.uniform(0.0, 1.0, size=(1, height, width, 3)), dtype=jnp.float32)
    return means, quats, scales, opacities, sh, viewmat, K, target


def bench_kernels(
    *,
    backends: list[str],
    quick: bool,
    warmup: int,
    iters: int,
) -> list[dict[str, Any]]:
    n = 16_384 if quick else 300_000
    W, H = (256, 144) if quick else (1280, 720)
    means, quats, scales, opacities, sh, viewmat, K, target = _make_random_scene(n, W, H, seed=7)
    sh0, shN = sh[:, :1, :], sh[:, 1:, :]
    pred_hwc = target[0]
    tgt_hwc = jnp.clip(target[0] + 0.05, 0.0, 1.0)
    rows: list[dict[str, Any]] = []

    for backend in backends:
        with _use_backend(backend):
            # 1. SH3 forward + backward
            @jax.jit
            def _sh_fwd(m, vm, s0, sN):
                return spherical_harmonics(3, m, vm, (s0, sN))

            @jax.jit
            def _sh_fwd_bwd(m, vm, s0, sN):
                return jax.value_and_grad(
                    lambda a, b, c: jnp.sum(spherical_harmonics(3, a, vm, (b, c))),
                    argnums=(0, 1, 2),
                )(m, s0, sN)

            t_sh_f = _time_fn(lambda: _sh_fwd(means, viewmat, sh0, shN), warmup=warmup, iters=iters)
            t_sh_fb = _time_fn(
                lambda: _sh_fwd_bwd(means, viewmat, sh0, shN), warmup=warmup, iters=iters
            )
            rows.append(
                {
                    "suite": "kernels",
                    "op": f"SH3 ({n})",
                    "backend": backend,
                    "fwd_ms": t_sh_f["median_ms"],
                    "fwd_bwd_ms": t_sh_fb["median_ms"],
                }
            )

            # 2. 3DGS Rasterizer forward + backward
            radii, m2d, depths, conics, _ = project_3dgs(
                means, None, quats, scales, viewmat, K, W, H, packed=False
            )
            _, isect_ids, flatten_ids = intersect_tiles(
                m2d, radii, depths, 16, (W + 15) // 16, (H + 15) // 16, packed=False
            )
            offsets = encode_tile_offsets(isect_ids, 1, (W + 15) // 16, (H + 15) // 16)
            cols = spherical_harmonics(3, means, viewmat, (sh0, shN))
            opas_c = opacities[None]
            jax.block_until_ready((offsets, flatten_ids, cols))

            @jax.jit
            def _rast_fwd(xy, con, c, o):
                return rasterize_3dgs(xy, con, c, o, W, H, 16, offsets, flatten_ids)

            @jax.jit
            def _rast_fb(xy, con, c, o):
                return jax.value_and_grad(
                    lambda a, b, col, op: jnp.sum(
                        rasterize_3dgs(a, b, col, op, W, H, 16, offsets, flatten_ids)[0]
                    ),
                    argnums=(0, 1, 2, 3),
                )(xy, con, c, o)

            t_rf = _time_fn(
                lambda: _rast_fwd(m2d, conics, cols, opas_c), warmup=warmup, iters=iters
            )
            t_rfb = _time_fn(
                lambda: _rast_fb(m2d, conics, cols, opas_c), warmup=warmup, iters=iters
            )
            rows.append(
                {
                    "suite": "kernels",
                    "op": f"3DGS Rasterizer ({n} @ {W}x{H})",
                    "backend": backend,
                    "fwd_ms": t_rf["median_ms"],
                    "fwd_bwd_ms": t_rfb["median_ms"],
                }
            )

            # 3. Fused L1+SSIM
            @jax.jit
            def _loss_fb(p, t):
                return jax.value_and_grad(lambda x: fused_l1_ssim_loss(x, t, 0.2))(p)

            t_loss = _time_fn(lambda: _loss_fb(pred_hwc, tgt_hwc), warmup=warmup, iters=iters)
            rows.append(
                {
                    "suite": "kernels",
                    "op": f"Fused L1+SSIM ({W}x{H})",
                    "backend": backend,
                    "fwd_ms": float("nan"),
                    "fwd_bwd_ms": t_loss["median_ms"],
                }
            )
    return rows


def bench_trainer(
    *,
    backends: list[str],
    quick: bool,
    warmup: int,
    iters: int,
) -> list[dict[str, Any]]:
    W, H = (256, 144) if quick else (1280, 720)
    configs = (
        [("3dgs", 8_192, "default"), ("2dgs", 4_096, "default"), ("3dgut", 4_096, "mcmc")]
        if quick
        else [
            ("3dgs", 300_000, "default"),
            ("3dgs", 300_000, "mcmc"),
            ("2dgs", 100_000, "default"),
            ("3dgut", 100_000, "mcmc"),
        ]
    )
    rows: list[dict[str, Any]] = []
    for mode, n, strat in configs:
        means, _, _, _, sh, viewmat, K, target = _make_random_scene(n, W, H, seed=11)
        cols = jnp.clip(sh[:, 0, :], 0.0, 1.0)
        for backend in backends:
            with _use_backend(backend):
                scene = create_splats_from_points(means, cols, sh_degree=3)
                cfg = TrainConfig(
                    mode=mode,  # type: ignore[arg-type]
                    strategy=strat,  # type: ignore[arg-type]
                    sh_degree=3,
                    max_steps=5000,
                    use_bucketing=True,
                )
                tr = Trainer(scene, cfg)
                # Steady-state SH3 step (avoid refine cadence)
                step_idx = 3001
                stats = _time_fn(
                    lambda: tr.train_step(step_idx, viewmat, K, target, sync_loss=True)["loss"],
                    warmup=warmup,
                    iters=iters,
                )
                med = stats["median_ms"]
                rows.append(
                    {
                        "suite": "trainer",
                        "mode": f"{mode} ({n} @ {W}x{H}, {strat})",
                        "backend": backend,
                        "min_ms": stats["min_ms"],
                        "median_ms": med,
                        "steps_per_sec": 1000.0 / max(med, 1e-9),
                    }
                )
    return rows


def bench_inference(*, backend: str, quick: bool, warmup: int, iters: int) -> list[dict[str, Any]]:
    cases = (
        [(16_384, 256, 144, 16), (16_384, 256, 144, 8)]
        if quick
        else [
            (300_000, 1280, 720, 16),
            (300_000, 1920, 1080, 16),
            (300_000, 1280, 720, 8),
            (300_000, 1920, 1080, 8),
        ]
    )
    rows: list[dict[str, Any]] = []
    for n, W, H, ts in cases:
        means, quats, scales, opacities, sh, viewmat, K, _ = _make_random_scene(n, W, H, seed=23)
        viewmat, K = viewmat[0], K[0]
        moved = viewmat.at[0, 3].add(0.012)
        for comp in ("none", "32b", "16b"):
            inf_scene = GaussianInferenceScene.from_gaussian_tensors(
                means=means,
                quats=quats,
                scales=scales,
                opacities=opacities,
                colors=sh,
                sh_degree=3,
                sh_compression=comp,  # type: ignore[arg-type]
                id=f"bench_{comp}",
            )
            with GaussianInferenceRenderer(inf_scene, tile_size=ts) as renderer:
                for label, views in (("fixed", (viewmat,)), ("moving", (moved, viewmat))):
                    cameras = cycle(views)
                    stats = _time_fn(
                        lambda: (
                            renderer.render(viewmat=next(cameras), K=K, width=W, height=H).frame
                        ),
                        warmup=warmup,
                        iters=iters,
                    )
                    med = stats["median_ms"]
                    rows.append(
                        {
                            "suite": "inference",
                            "backend": backend,
                            "case": f"{n} @ {W}x{H} (ts={ts}, {label})",
                            "compression": comp,
                            "min_ms": stats["min_ms"],
                            "median_ms": med,
                            "fps": 1000.0 / max(med, 1e-9),
                        }
                    )
    return rows


def _format_markdown(results: dict[str, list[dict[str, Any]]]) -> str:
    lines: list[str] = []
    if results.get("kernels"):
        lines.append("### Core Kernels")
        lines.append("| Op | Backend | Fwd (ms) | Fwd+Bwd (ms) |")
        lines.append("| :--- | :--- | ---: | ---: |")
        for r in results["kernels"]:
            fwd = "—" if np.isnan(r["fwd_ms"]) else f"{r['fwd_ms']:.3f}"
            lines.append(f"| {r['op']} | `{r['backend']}` | {fwd} | {r['fwd_bwd_ms']:.3f} |")
        lines.append("")
    if results.get("trainer"):
        lines.append("### End-to-End Trainer")
        lines.append("| Workload | Backend | Min (ms) | Median (ms) | Throughput (step/s) |")
        lines.append("| :--- | :--- | ---: | ---: | ---: |")
        for r in results["trainer"]:
            lines.append(
                f"| {r['mode']} | `{r['backend']}` | {r['min_ms']:.3f} | "
                f"{r['median_ms']:.3f} | {r['steps_per_sec']:.1f} |"
            )
        lines.append("")
    if results.get("inference"):
        lines.append("### Compressed Inference Rendering")
        lines.append("| Workload | Backend | Compression | Min (ms) | Median (ms) | FPS |")
        lines.append("| :--- | :--- | :--- | ---: | ---: | ---: |")
        for r in results["inference"]:
            lines.append(
                f"| {r['case']} | `{r['backend']}` | `{r['compression']}` | {r['min_ms']:.3f} | "
                f"{r['median_ms']:.3f} | {r['fps']:.1f} |"
            )
        lines.append("")
    return "\n".join(lines)


def run_benchmark(
    *,
    suites: list[str],
    backends: list[str] | None = None,
    quick: bool = False,
    warmup: int = 2,
    iters: int = 8,
    output_json: Path | None = None,
) -> dict[str, Any]:
    if warmup < 0 or iters <= 0:
        raise ValueError("warmup must be non-negative and iters must be positive")
    if backends is None:
        detected: list[str] = []
        if cute_available():
            detected.append("cute")
        if pallas_available():
            detected.append("pallas")
        backends = detected or ["jax"]

    report: dict[str, Any] = {
        "device": str(jax.devices()[0]),
        "device_kind": jax.devices()[0].device_kind,
        "jax_version": jax.__version__,
        "warmup": warmup,
        "iters": iters,
        "backends": backends,
        "quick": quick,
        "results": {},
    }
    if "kernels" in suites:
        report["results"]["kernels"] = bench_kernels(
            backends=backends, quick=quick, warmup=warmup, iters=iters
        )
    if "trainer" in suites:
        report["results"]["trainer"] = bench_trainer(
            backends=backends, quick=quick, warmup=warmup, iters=iters
        )
    if "inference" in suites:
        report["results"]["inference"] = []
        for backend in backends:
            with _use_backend(backend):
                report["results"]["inference"].extend(
                    bench_inference(backend=backend, quick=quick, warmup=warmup, iters=iters)
                )
    memory = jax.devices()[0].memory_stats() or {}
    report["peak_bytes_in_use"] = memory.get("peak_bytes_in_use")

    md = _format_markdown(report["results"])
    print(f"Device: {report['device']}\n")
    print(md)
    if report["peak_bytes_in_use"] is not None:
        print(f"Peak JAX allocator usage: {report['peak_bytes_in_use'] / 2**20:.1f} MiB")
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _measurements(report: dict[str, Any]) -> dict[str, float]:
    metrics = {}
    for suite, rows in report["results"].items():
        for row in rows:
            case = " ".join(
                str(row[k]) for k in ("backend", "op", "mode", "case", "compression") if k in row
            )
            for field in ("median_ms", "fwd_ms", "fwd_bwd_ms"):
                if field in row and not (field == "fwd_ms" and np.isnan(row[field])):
                    metrics[f"{suite} {case} {field}"] = row[field]
    if report.get("peak_bytes_in_use") is not None:
        metrics["peak_bytes_in_use"] = report["peak_bytes_in_use"]
    return metrics


def check_regressions(baseline: dict[str, Any], current: dict[str, Any], tolerance: float) -> None:
    """Compare identical benchmark workloads and process-wide JAX allocator peaks."""
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Regression tolerance must be finite and non-negative")
    for key in ("device_kind", "jax_version", "quick", "warmup", "iters", "backends"):
        if key not in baseline or baseline[key] != current[key]:
            raise ValueError(f"Incompatible benchmark baseline for {key}")
    before, after = _measurements(baseline), _measurements(current)
    if not before or before.keys() != after.keys():
        raise ValueError("Benchmark workloads or available metrics differ")
    regressions = []
    for name, old in before.items():
        new = after[name]
        if not (0 < old < float("inf") and 0 < new < float("inf")):
            raise ValueError(f"Invalid measurement for {name}")
        delta = (new / old - 1) * 100
        if new > old * (1 + tolerance / 100):
            regressions.append(f"{name} {old:.4g} -> {new:.4g} ({delta:+.1f}%)")
    if regressions:
        raise RuntimeError("Performance regression\n" + "\n".join(regressions))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Reproducible throughput benchmarks for splatax.")
    parser.add_argument(
        "--suites",
        nargs="+",
        choices=("kernels", "trainer", "inference"),
        default=["kernels", "trainer", "inference"],
    )
    parser.add_argument("--backends", nargs="+", choices=("cute", "pallas", "jax"), default=None)
    parser.add_argument("--quick", action="store_true", help="Run small/fast sanity benchmark.")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--baseline", type=Path, help="Compare with a previous JSON report")
    parser.add_argument(
        "--max-regression-pct",
        type=float,
        default=5.0,
        help="Maximum increase in latency or peak memory (default 5%%)",
    )
    args = parser.parse_args(argv)
    if args.baseline and args.output_json and args.baseline.resolve() == args.output_json.resolve():
        parser.error("Use a separate --output-json file to preserve the baseline")
    baseline = json.loads(args.baseline.read_text()) if args.baseline else None
    report = run_benchmark(
        suites=args.suites,
        backends=args.backends,
        quick=args.quick,
        warmup=args.warmup,
        iters=args.iters,
        output_json=args.output_json,
    )
    if baseline is not None:
        check_regressions(baseline, report, args.max_regression_pct)


if __name__ == "__main__":
    main()
