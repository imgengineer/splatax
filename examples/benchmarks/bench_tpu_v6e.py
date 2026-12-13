# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark and numerical-parity suite for Pallas Mosaic TPU vs pure JAX on TPU v5e/v6e.

Usage:
    # Quick smoke benchmark (16k Gaussians @ 256x144)
    python examples/benchmarks/bench_tpu_v6e.py --preset quick

    # Medium 3DGS benchmark (100k Gaussians @ 640x360)
    python examples/benchmarks/bench_tpu_v6e.py --preset medium

    # Full 720p 3DGS benchmark (300k Gaussians @ 1280x720)
    python examples/benchmarks/bench_tpu_v6e.py --preset full
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from splatax import (
    adam,
    fully_fused_projection,
    fused_l1_ssim_loss,
    isect_offset_encode,
    isect_tiles,
    rasterize_to_pixels,
    spherical_harmonics,
)
from splatax.training import TrainConfig, Trainer, create_splats_from_points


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


def _time_fn(fn, *, warmup: int = 2, iters: int = 8) -> dict[str, float]:
    t_compile0 = time.perf_counter()
    out = fn()
    jax.block_until_ready(out)
    compile_ms = (time.perf_counter() - t_compile0) * 1000.0
    for _ in range(max(warmup - 1, 0)):
        out = fn()
        jax.block_until_ready(out)
    times_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        jax.block_until_ready(out)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "compile_ms": compile_ms,
        "min_ms": float(np.min(arr)),
        "median_ms": float(np.median(arr)),
        "mean_ms": float(np.mean(arr)),
    }


def _make_scene(n: int, width: int, height: int, seed: int = 7):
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


def _rel_l2(a, b) -> float:
    af = np.asarray(a, dtype=np.float64)
    bf = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(af - bf) / max(np.linalg.norm(bf), 1e-12))


def run_suite(
    *,
    n: int,
    width: int,
    height: int,
    backends: list[str],
    warmup: int,
    iters: int,
    skip_jax_rast_bwd: bool,
    run_trainer: bool,
) -> dict[str, Any]:
    means, quats, scales, opacities, sh, viewmat, K, target = _make_scene(n, width, height)
    sh0, shN = sh[:, :1, :], sh[:, 1:, :]
    pred_hwc = target[0]
    tgt_hwc = jnp.clip(target[0] + 0.05, 0.0, 1.0)
    tw, th = (width + 15) // 16, (height + 15) // 16

    # Shared precomputed projection + intersections for rasterizer microbenchmark
    with _use_backend("pallas" if "pallas" in backends else "jax"):
        radii, m2d, depths, conics, _ = fully_fused_projection(
            means, None, quats, scales, viewmat, K, width, height, opacities=opacities
        )
        _, isect_ids, flatten_ids = isect_tiles(
            m2d, radii, depths, 16, tw, th, conics=conics, opacities=opacities[None]
        )
        offsets = isect_offset_encode(isect_ids, 1, tw, th)
        cols = spherical_harmonics(3, means, viewmat, (sh0, shN), clamp_rgb=True)
    opas_c = opacities[None]
    jax.block_until_ready((radii, m2d, depths, conics, offsets, flatten_ids, cols))
    n_isects = int(flatten_ids.shape[0])

    rows: list[dict[str, Any]] = []
    parity_ref: dict[str, Any] = {}

    for backend in backends:
        with _use_backend(backend):
            # 1. Projection fwd+bwd
            @jax.jit
            def _proj_fb(m, q, s, vm):
                return jax.value_and_grad(
                    lambda a, b, c: sum(
                        jnp.sum(x)
                        for x in fully_fused_projection(
                            a, None, b, c, vm, K, width, height, calc_compensations=True, opacities=opacities
                        )[1:]
                    ),
                    argnums=(0, 1, 2),
                )(m, q, s)

            t_proj = _time_fn(lambda: _proj_fb(means, quats, scales, viewmat), warmup=warmup, iters=iters)
            rows.append({"op": f"Projection fwd+bwd ({n})", "backend": backend, **t_proj})

            # 2. Isect + AccuTile + Offset
            @jax.jit
            def _isect_fn(xy, r, d, cn, op):
                tpg, ids, fids, pc = isect_tiles(
                    xy, r, d, 16, tw, th, conics=cn, opacities=op, max_isects=max(n_isects, 4096), _return_pair_count=True
                )
                off = isect_offset_encode(ids, 1, tw, th, _pair_count=pc)
                return tpg, off, fids

            t_isect = _time_fn(lambda: _isect_fn(m2d, radii, depths, conics, opas_c), warmup=warmup, iters=iters)
            rows.append({"op": f"Isect+AccuTile+Offset ({n_isects})", "backend": backend, **t_isect})

            # 3. SH3 fwd+bwd
            @jax.jit
            def _sh_fb(m, vm, s0, sN):
                return jax.value_and_grad(
                    lambda a, b, c: jnp.sum(spherical_harmonics(3, a, vm, (b, c), clamp_rgb=True)),
                    argnums=(0, 1, 2),
                )(m, s0, sN)

            t_sh = _time_fn(lambda: _sh_fb(means, viewmat, sh0, shN), warmup=warmup, iters=iters)
            rows.append({"op": f"SH3 fwd+bwd ({n})", "backend": backend, **t_sh})

            # 4. Rasterize fwd (note: pure JAX vmap(while_loop) hits an XLA SparseCore bug on TPU v6e)
            if not (backend == "jax" and skip_jax_rast_bwd):
                @jax.jit
                def _rast_fwd(xy, con, c, o):
                    return rasterize_to_pixels(xy, con, c, o, width, height, 16, offsets, flatten_ids)

                t_rf = _time_fn(lambda: _rast_fwd(m2d, conics, cols, opas_c), warmup=warmup, iters=iters)
                rows.append({"op": f"Rasterize3DGS fwd ({width}x{height})", "backend": backend, **t_rf})
                if "rast_fwd" not in parity_ref:
                    parity_ref["rast_fwd"] = _rast_fwd(m2d, conics, cols, opas_c)
                else:
                    out_cand = _rast_fwd(m2d, conics, cols, opas_c)
                    print(
                        f"[parity] rast_fwd rgb rel_l2={_rel_l2(out_cand[0], parity_ref['rast_fwd'][0]):.3e} "
                        f"alpha rel_l2={_rel_l2(out_cand[1], parity_ref['rast_fwd'][1]):.3e}"
                    )

            # 5. Rasterize fwd+bwd
            if not (backend == "jax" and skip_jax_rast_bwd):
                @jax.jit
                def _rast_fb(xy, con, c, o):
                    return jax.value_and_grad(
                        lambda a, b, col, op: jnp.sum(
                            rasterize_to_pixels(a, b, col, op, width, height, 16, offsets, flatten_ids)[0]
                        ),
                        argnums=(0, 1, 2, 3),
                    )(xy, con, c, o)

                t_rfb = _time_fn(lambda: _rast_fb(m2d, conics, cols, opas_c), warmup=warmup, iters=iters)
                rows.append({"op": f"Rasterize3DGS fwd+bwd ({width}x{height})", "backend": backend, **t_rfb})

            # 6. Fused L1+SSIM fwd+bwd
            @jax.jit
            def _loss_fb(p, t):
                return jax.value_and_grad(lambda x: fused_l1_ssim_loss(x, t, 0.2))(p)

            t_loss = _time_fn(lambda: _loss_fb(pred_hwc, tgt_hwc), warmup=warmup, iters=iters)
            rows.append({"op": f"Fused L1+SSIM fwd+bwd ({width}x{height})", "backend": backend, **t_loss})

            # 7. SelectiveAdam (shN [N, 15, 3])
            vis = jnp.any(radii[0] > 0, axis=-1)
            g_shn = jnp.ones_like(shN) * 1e-3
            m_shn = jnp.zeros_like(shN)
            v_shn = jnp.zeros_like(shN)

            @jax.jit
            def _adam_fn(p, g, m, v, vis_m):
                return adam(p, g, m, v, vis_m, 1e-3, 0.9, 0.999, 1e-15)

            t_adam = _time_fn(lambda: _adam_fn(shN, g_shn, m_shn, v_shn, vis), warmup=warmup, iters=iters)
            rows.append({"op": f"SelectiveAdam shN ({n}x15x3)", "backend": backend, **t_adam})

            # 8. End-to-end Trainer step
            if run_trainer and not (backend == "jax" and skip_jax_rast_bwd):
                rgb_init = jnp.clip(sh[:, 0, :], 0.0, 1.0)
                scene = create_splats_from_points(means, rgb_init, sh_degree=3)
                cfg = TrainConfig(
                    mode="3dgs",
                    strategy="default",
                    sh_degree=3,
                    max_steps=5000,
                    use_bucketing=True,
                )
                tr = Trainer(scene, cfg)
                t_tr = _time_fn(
                    lambda: tr.train_step(3001, viewmat, K, target, sync_loss=True)["loss"],
                    warmup=warmup,
                    iters=iters,
                )
                rows.append({"op": f"Trainer 3DGS step ({n} @ {width}x{height})", "backend": backend, **t_tr})

    return {
        "device": str(jax.devices()[0]),
        "n": n,
        "width": width,
        "height": height,
        "n_isects": n_isects,
        "rows": rows,
    }


def _print_report(report: dict[str, Any]) -> None:
    print(
        f"\nDevice: {report['device']} | N={report['n']} | "
        f"{report['width']}x{report['height']} | n_isects={report['n_isects']}\n"
    )
    by_op: dict[str, dict[str, dict[str, Any]]] = {}
    order: list[str] = []
    for r in report["rows"]:
        op = r["op"]
        if op not in by_op:
            by_op[op] = {}
            order.append(op)
        by_op[op][r["backend"]] = r

    print("| Operator | `jax` median (ms) | `pallas` median (ms) | Speedup | `pallas` compile (ms) |")
    print("| :--- | ---: | ---: | ---: | ---: |")
    for op in order:
        rj = by_op[op].get("jax")
        rp = by_op[op].get("pallas")
        j_str = f"{rj['median_ms']:.3f}" if rj else "—"
        p_str = f"{rp['median_ms']:.3f}" if rp else "—"
        c_str = f"{rp['compile_ms']:.1f}" if rp else "—"
        sp_str = f"{rj['median_ms'] / max(rp['median_ms'], 1e-9):.2f}x" if (rj and rp) else "—"
        print(f"| {op} | {j_str} | {p_str} | {sp_str} | {c_str} |")


def main(argv: list[str] | None = None) -> None:
    presets = {
        "quick": (16_384, 256, 144),
        "medium": (100_000, 640, 360),
        "full": (300_000, 1280, 720),
    }
    parser = argparse.ArgumentParser(description="Benchmark Pallas Mosaic TPU vs pure JAX.")
    parser.add_argument("--preset", choices=tuple(presets.keys()), default="quick")
    parser.add_argument("--backends", nargs="+", choices=("jax", "pallas"), default=["jax", "pallas"])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--skip-jax-rast-bwd", action="store_true")
    parser.add_argument("--no-trainer", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    n, w, h = presets[args.preset]
    report = run_suite(
        n=n,
        width=w,
        height=h,
        backends=args.backends,
        warmup=args.warmup,
        iters=args.iters,
        skip_jax_rast_bwd=args.skip_jax_rast_bwd,
        run_trainer=not args.no_trainer,
    )
    _print_report(report)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
