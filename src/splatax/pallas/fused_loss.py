"""Pallas-Triton GPU fused 11x11 separable Gaussian L1 + SSIM loss and gradient kernel."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array, lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

_GAUSS = (
    0.001028380123898387,
    0.0075987582094967365,
    0.036000773310661316,
    0.10936068743467331,
    0.21300552785396576,
    0.26601171493530273,
    0.21300552785396576,
    0.10936068743467331,
    0.036000773310661316,
    0.0075987582094967365,
    0.001028380123898387,
)
_RADIUS = 5
_TILE_W = 32
_STRIP_H = 32


def _v_dot_11(win: tuple[Array, ...]) -> Array:
    """Symmetric 11-tap vertical Gaussian reduction across a register window."""
    return (
        jnp.float32(_GAUSS[0]) * (win[0] + win[10])
        + jnp.float32(_GAUSS[1]) * (win[1] + win[9])
        + jnp.float32(_GAUSS[2]) * (win[2] + win[8])
        + jnp.float32(_GAUSS[3]) * (win[3] + win[7])
        + jnp.float32(_GAUSS[4]) * (win[4] + win[6])
        + jnp.float32(_GAUSS[5]) * win[5]
    )


def _ssim_fwd_partials_pallas(
    pred_1d: Array, tgt_1d: Array, height: int, width: int, uint8_target: bool
):
    """Fused 2D separable stats blur (register sliding window) -> SSIM+L1 loss & partials."""
    hw = height * width
    gx_tiles = pl.cdiv(width, _TILE_W)
    gy_tiles = pl.cdiv(height, _STRIP_H)
    weight_py = -0.2 / float(width * height * 3)

    def kernel(p_ref, t_ref, p0_ref, p1_ref, p2_ref, loss_ref):
        c = pl.program_id(0)
        by = pl.program_id(1)
        bx = pl.program_id(2)
        y0 = by * jnp.int32(_STRIP_H)
        xs = bx * jnp.int32(_TILE_W) + jnp.arange(_TILE_W, dtype=jnp.int32)
        in_x = xs < jnp.int32(width)
        c_off = c * jnp.int32(hw)
        z = jnp.zeros((_TILE_W,), dtype=jnp.float32)

        def _hblur_row(y_row):
            in_y = (y_row >= jnp.int32(0)) & (y_row < jnp.int32(height))
            row_base = y_row * jnp.int32(width)
            sx = z
            sx2 = z
            sy = z
            sy2 = z
            sxy = z
            for d in range(2 * _RADIUS + 1):
                gw = jnp.float32(_GAUSS[d])
                gx = xs + jnp.int32(d - _RADIUS)
                ok = in_y & (gx >= jnp.int32(0)) & (gx < jnp.int32(width))
                pidx = (row_base + gx) * jnp.int32(3) + c
                xv = plgpu.load(p_ref.at[pidx], mask=ok, other=jnp.float32(0.0))
                if uint8_target:
                    yv = plgpu.load(t_ref.at[pidx], mask=ok, other=jnp.uint8(0)).astype(
                        jnp.float32
                    ) * jnp.float32(1.0 / 255.0)
                else:
                    yv = plgpu.load(t_ref.at[pidx], mask=ok, other=jnp.float32(0.0))
                sx = sx + xv * gw
                sx2 = sx2 + xv * xv * gw
                sy = sy + yv * gw
                sy2 = sy2 + yv * yv * gw
                sxy = sxy + xv * yv * gw
            return sx, sx2, sy, sy2, sxy

        z10 = (z,) * (2 * _RADIUS)

        def _prefill(r, carry):
            wx, wx2, wy, wy2, wxy = carry
            nx, nx2, ny, ny2, nxy = _hblur_row(y0 + r - jnp.int32(_RADIUS))
            return (
                (*wx[1:], nx),
                (*wx2[1:], nx2),
                (*wy[1:], ny),
                (*wy2[1:], ny2),
                (*wxy[1:], nxy),
            )

        w_x, w_x2, w_y, w_y2, w_xy = lax.fori_loop(
            0, 2 * _RADIUS, _prefill, (z10, z10, z10, z10, z10)
        )

        def _row_body(s, carry):
            wx, wx2, wy, wy2, wxy, acc_loss = carry
            y_out = y0 + s
            nx, nx2, ny, ny2, nxy = _hblur_row(y_out + jnp.int32(_RADIUS))
            mx = _v_dot_11((*wx, nx))
            xx = _v_dot_11((*wx2, nx2))
            my = _v_dot_11((*wy, ny))
            yy = _v_dot_11((*wy2, ny2))
            xy = _v_dot_11((*wxy, nxy))

            a = mx * mx + my * my + jnp.float32(0.0001)
            b = (xx - mx * mx) + (yy - my * my) + jnp.float32(0.0009)
            cc = jnp.float32(2.0) * mx * my + jnp.float32(0.0001)
            dd = jnp.float32(2.0) * (xy - mx * my) + jnp.float32(0.0009)
            inv_a = jnp.float32(1.0) / a
            inv_b = jnp.float32(1.0) / b
            ssim = cc * dd * inv_a * inv_b

            wt = jnp.float32(weight_py)
            p0 = (
                jnp.float32(2.0) * my * (dd - cc) * inv_a * inv_b
                + jnp.float32(2.0) * mx * ssim * (inv_b - inv_a)
            ) * wt
            p1 = jnp.float32(-1.0) * ssim * inv_b * wt
            p2 = jnp.float32(2.0) * cc * inv_a * inv_b * wt

            in_out = (y_out < jnp.int32(height)) & in_x
            oidx = c_off + y_out * jnp.int32(width) + xs
            plgpu.store(p0_ref.at[oidx], p0, mask=in_out)
            plgpu.store(p1_ref.at[oidx], p1, mask=in_out)
            plgpu.store(p2_ref.at[oidx], p2, mask=in_out)

            pidx = (y_out * jnp.int32(width) + xs) * jnp.int32(3) + c
            xv_o = plgpu.load(p_ref.at[pidx], mask=in_out, other=jnp.float32(0.0))
            if uint8_target:
                yv_o = plgpu.load(t_ref.at[pidx], mask=in_out, other=jnp.uint8(0)).astype(
                    jnp.float32
                ) * jnp.float32(1.0 / 255.0)
            else:
                yv_o = plgpu.load(t_ref.at[pidx], mask=in_out, other=jnp.float32(0.0))
            pix_loss = jnp.where(
                in_out,
                jnp.float32(0.2) * (jnp.float32(1.0) - ssim)
                + jnp.float32(0.8) * jnp.abs(xv_o - yv_o),
                jnp.float32(0.0),
            )
            return (
                (*wx[1:], nx),
                (*wx2[1:], nx2),
                (*wy[1:], ny),
                (*wy2[1:], ny2),
                (*wxy[1:], nxy),
                acc_loss + jnp.sum(pix_loss),
            )

        _, _, _, _, _, total_loss = lax.fori_loop(
            0, _STRIP_H, _row_body, (w_x, w_x2, w_y, w_y2, w_xy, jnp.float32(0.0))
        )
        blk_id = (c * jnp.int32(gy_tiles) + by) * jnp.int32(gx_tiles) + bx
        loss_ref[blk_id] = total_loss

    shape = jax.ShapeDtypeStruct((3 * hw,), jnp.float32)
    return pl.pallas_call(
        kernel,
        out_shape=(
            shape,
            shape,
            shape,
            jax.ShapeDtypeStruct((3 * gy_tiles * gx_tiles,), jnp.float32),
        ),
        grid=(3, gy_tiles, gx_tiles),
        compiler_params=plgpu.CompilerParams(num_warps=1, num_stages=2),
    )(pred_1d, tgt_1d)


def _ssim_bwd_grad_pallas(
    pred_1d: Array,
    tgt_1d: Array,
    p0: Array,
    p1: Array,
    p2: Array,
    height: int,
    width: int,
    uint8_target: bool,
) -> Array:
    """Fused 2D separable blur of SSIM partials (register sliding window) -> RGB gradient."""
    hw = height * width
    gx_tiles = pl.cdiv(width, _TILE_W)
    gy_tiles = pl.cdiv(height, _STRIP_H)
    l1_scale_py = 0.8 / float(width * height * 3)

    def kernel(p_ref, t_ref, p0_r, p1_r, p2_r, grad_ref):
        c = pl.program_id(0)
        by = pl.program_id(1)
        bx = pl.program_id(2)
        y0 = by * jnp.int32(_STRIP_H)
        xs = bx * jnp.int32(_TILE_W) + jnp.arange(_TILE_W, dtype=jnp.int32)
        in_x = xs < jnp.int32(width)
        c_off = c * jnp.int32(hw)
        z = jnp.zeros((_TILE_W,), dtype=jnp.float32)

        def _hblur_p(y_row):
            in_y = (y_row >= jnp.int32(0)) & (y_row < jnp.int32(height))
            row_base = c_off + y_row * jnp.int32(width)
            b0 = z
            b1 = z
            b2 = z
            for d in range(2 * _RADIUS + 1):
                gw = jnp.float32(_GAUSS[d])
                gx = xs + jnp.int32(d - _RADIUS)
                ok = in_y & (gx >= jnp.int32(0)) & (gx < jnp.int32(width))
                sidx = row_base + gx
                b0 = b0 + plgpu.load(p0_r.at[sidx], mask=ok, other=jnp.float32(0.0)) * gw
                b1 = b1 + plgpu.load(p1_r.at[sidx], mask=ok, other=jnp.float32(0.0)) * gw
                b2 = b2 + plgpu.load(p2_r.at[sidx], mask=ok, other=jnp.float32(0.0)) * gw
            return b0, b1, b2

        z10 = (z,) * (2 * _RADIUS)

        def _prefill_p(r, carry):
            wb0, wb1, wb2 = carry
            nb0, nb1, nb2 = _hblur_p(y0 + r - jnp.int32(_RADIUS))
            return ((*wb0[1:], nb0), (*wb1[1:], nb1), (*wb2[1:], nb2))

        w0, w1, w2 = lax.fori_loop(0, 2 * _RADIUS, _prefill_p, (z10, z10, z10))

        def _row_body(s, carry):
            wb0, wb1, wb2 = carry
            y_out = y0 + s
            nb0, nb1, nb2 = _hblur_p(y_out + jnp.int32(_RADIUS))
            s0 = _v_dot_11((*wb0, nb0))
            s1 = _v_dot_11((*wb1, nb1))
            s2 = _v_dot_11((*wb2, nb2))

            in_out = (y_out < jnp.int32(height)) & in_x
            pidx = (y_out * jnp.int32(width) + xs) * jnp.int32(3) + c
            a = plgpu.load(p_ref.at[pidx], mask=in_out, other=jnp.float32(0.0))
            if uint8_target:
                b = plgpu.load(t_ref.at[pidx], mask=in_out, other=jnp.uint8(0)).astype(
                    jnp.float32
                ) * jnp.float32(1.0 / 255.0)
            else:
                b = plgpu.load(t_ref.at[pidx], mask=in_out, other=jnp.float32(0.0))
            sgn = jnp.where(
                a > b, jnp.float32(1.0), jnp.where(a < b, jnp.float32(-1.0), jnp.float32(0.0))
            )
            grad = s0 + jnp.float32(2.0) * a * s1 + b * s2 + sgn * jnp.float32(l1_scale_py)
            plgpu.store(grad_ref.at[pidx], grad, mask=in_out)
            return ((*wb0[1:], nb0), (*wb1[1:], nb1), (*wb2[1:], nb2))

        lax.fori_loop(0, _STRIP_H, _row_body, (w0, w1, w2))

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((hw * 3,), jnp.float32),
        grid=(3, gy_tiles, gx_tiles),
        compiler_params=plgpu.CompilerParams(num_warps=1, num_stages=2),
    )(pred_1d, tgt_1d, p0, p1, p2)


def fused_loss_and_grad_pallas(prediction: Array, target: Array) -> tuple[Array, Array]:
    """Mean 0.8 * L1 + 0.2 * (1 - SSIM) and its image gradient via 2-pass Pallas-Triton."""
    height, width, channels = prediction.shape
    if channels != 3 or target.shape != prediction.shape:
        raise ValueError("L1+SSIM expects matching HWC RGB images")
    uint8_target = target.dtype == jnp.uint8
    p_1d = prediction.astype(jnp.float32).reshape(-1)
    t_1d = target.reshape(-1) if uint8_target else target.astype(jnp.float32).reshape(-1)

    p0, p1, p2, blk_loss = _ssim_fwd_partials_pallas(p_1d, t_1d, height, width, uint8_target)
    grad = _ssim_bwd_grad_pallas(p_1d, t_1d, p0, p1, p2, height, width, uint8_target)
    return jnp.sum(blk_loss) / jnp.float32(prediction.size), grad.reshape(prediction.shape)


__all__ = ["fused_loss_and_grad_pallas"]
