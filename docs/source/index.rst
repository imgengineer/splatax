splatax
=======

.. image:: assets/splatax-logo.svg
   :class: only-light
   :width: 520
   :align: center
   :alt: splatax

.. image:: assets/splatax-logo-dark.svg
   :class: only-dark
   :width: 520
   :align: center
   :alt: splatax

Overview
--------

*splatax* is an open-source **JAX**, **Flax NNX**, **NVIDIA CUTLASS CuTe DSL**, and
**Pallas Mosaic GPU** library for accelerated differentiable rasterization of Gaussians,
providing drop-in `gsplat <https://github.com/nerfstudio-project/gsplat>`_ (v1.6.0)
:cite:p:`ye2025gsplat` API parity across **2DGS**, **3DGS**, **3DGUT / Eval3D**,
**dynamic 4DGS**, and **spinning LiDAR**.

Inspired by the SIGGRAPH paper *3D Gaussian Splatting for Real-Time Radiance Field
Rendering* :cite:p:`kerbl3Dgaussians` and upstream *gsplat*, *splatax* is engineered
end-to-end for XLA / JAX and CUDA 13:

* **Three-Tier Standalone Backend Dispatch under ``@jax.jit``**: Automatically selects
  one complete backend by device architecture without cross-GPU per-op fallback:
  **Pallas Mosaic GPU** (``splatax.pallas``, complete operator suite on Hopper/Blackwell
  ``sm_90+``) → **CuTe DSL** (``splatax.kernels``, complete operator suite on pre-Hopper
  NVIDIA GPUs) → **Pure JAX** (``splatax._impl``, CPU and ``float64`` reference). Control
  at runtime with ``SPLATAX_BACKEND=auto|pallas|cute|jax``.

* **Memory & Training Efficiency**: On Mip-NeRF 360 (7 scenes, 30k steps), ``splatax``
  reproduces upstream 3DGS quality (**28.96 dB PSNR / 0.870 SSIM** vs 28.95 dB /
  0.870 for ``gsplat``) while using **44% less peak GPU memory** than ``gsplat``
  (**3.15 GB** vs 5.58 GB) and **65% less** than Inria 3DGS, finishing 30k steps in
  **2m21s** (7k in **30.9 s**) with zero-copy ``donate_argnums`` steps, quarter-octave
  capacity bucketing, on-device GPU densification, and 4-worker ``grain.DataLoader``
  streaming. See :doc:`tests/eval` for the complete 70-run benchmark tables.

* **Zero-Unpack Compressed Inference (1,200+ FPS)**: ``GaussianInferenceScene`` and
  ``GaussianInferenceRenderer`` decode FP16 / ``32b`` / ``16b`` YCoCg SH3 bitstreams
  directly in GPU registers on both Pallas Mosaic GPU and CuTe DSL, reaching
  **1,225–1,690 FPS** at 1M Gaussians @ 720p. See :doc:`examples/large_scale` and
  :doc:`tests/profile`.

* **Full Sensor & Modality Coverage**: Supports **3DGS** (:cite:p:`kerbl3Dgaussians`),
  **2DGS** surfels (:cite:p:`huang20242dgs`), **AbsGS** (:cite:p:`ye2024absgs`),
  **Mip-Splatting** anti-aliasing (:cite:p:`yu2024mipsplatting`), **3DGS-MCMC**
  (:cite:p:`kheradmand2024mcmc`), **3DGUT / Eval3D** distorted & rolling-shutter cameras
  (:cite:p:`wu20253dgut`), **spinning LiDAR**, **dynamic 4DGS**, and multi-GPU
  ``distributed=True`` rasterization.

Installation
------------

*splatax* requires **Python >= 3.12**. On Linux with CUDA 13, installing with
`uv <https://docs.astral.sh/uv/>`_ pulls ``jax[cuda13]>=0.12.1``,
``nvidia-cutlass-dsl[cu13]>=4.9.0``, ``flax>=0.12.12``, ``grain>=0.2.19``, and
``orbax-checkpoint>=0.12.12`` automatically:

.. code-block:: bash

   git clone https://github.com/imgengineer/splatax.git
   cd splatax

   # Default install (CUDA 13 + CuTe DSL + Pallas Mosaic GPU)
   uv sync

   # Optional: include NVIDIA NCore v4 dataset support and dev tools
   uv sync --extra ncore --group dev

Alternatively, install in editable mode with ``pip``:

.. code-block:: bash

   pip install -e .           # Default install (CUDA 13 + CuTe DSL)
   pip install -e ".[ncore]"  # With NVIDIA NCore v4 support

.. note::

   **CPU-only Linux**: macOS resolves CPU ``jax`` automatically. On CPU-only Linux machines
   without an NVIDIA GPU, install without CUDA wheels or force CPU at runtime via
   ``JAX_PLATFORMS=cpu``:

   .. code-block:: bash

      pip install chex flax grain jax optax orbax-checkpoint pillow plyfile scipy viser
      pip install --no-deps -e .

Quickstart
----------

Differentiable Rasterization under ``@jax.jit``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   import jax
   from splatax import rasterization, rasterization_2dgs

   @jax.jit
   def render_3dgs(means, quats, scales, opacities, colors, viewmats, Ks):
       return rasterization(
           means=means,          # [N, 3]
           quats=quats,          # [N, 4] wxyz
           scales=scales,        # [N, 3]
           opacities=opacities,  # [N]
           colors=colors,        # [N, 3], [N, K, 3], or (sh0, shN)
           viewmats=viewmats,    # [C, 4, 4] world-to-camera
           Ks=Ks,                # [C, 3, 3]
           width=1280,
           height=720,
           sh_degree=3,
           packed=False,
           render_mode="RGB+ED",
       )

   # For 2DGS surfels call `rasterization_2dgs(...)`;
   # for 3DGUT distorted / rolling-shutter cameras pass `with_ut=True, with_eval3d=True`.

Zero-Copy End-to-End Training with ``Trainer``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   from splatax.training import TrainConfig, Trainer, create_splats_from_points

   scene = create_splats_from_points(points, colors, sh_degree=3)
   config = TrainConfig(
       mode="3dgs",
       strategy="default",
       sh_degree=3,
       max_steps=30_000,
       use_bucketing=True,
       cache_images=False,  # 4-worker Grain DataLoader streaming by default
       num_workers=4,
   )
   trainer = Trainer(scene, config=config)
   metrics = trainer.train_step(step=0, viewmats=viewmats, Ks=Ks, target_rgb=target_rgb)

CLI Entrypoints
^^^^^^^^^^^^^^^

Installing ``splatax`` provides three CLI commands out of the box:

* ``splatax-train`` — End-to-end COLMAP trainer (3DGS / 2DGS / 3DGUT, Default / MCMC,
  Orbax checkpoints, PLY export, Grain 4-worker DataLoader).
* ``splatax-view`` — Interactive real-time Viser viewer (``3dgs``, ``2dgs``, ``3dgut``,
  and compressed ``inference`` modes).
* ``splatax-profile`` — Kernel and end-to-end training profiler.

Contents
--------

.. toctree::
   :maxdepth: 1
   :caption: Examples

   examples/colmap
   examples/image
   examples/large_scale
   examples/ncore
   examples/dynamic_surgical

.. toctree::
   :maxdepth: 1
   :caption: Conventions

   conventions/data_conventions

.. toctree::
   :maxdepth: 1
   :caption: Python API

   apis/rasterization
   apis/strategy
   apis/training
   apis/compression
   apis/contrib
   apis/utils

.. toctree::
   :maxdepth: 1
   :caption: Tests & Benchmarks

   tests/eval
   tests/profile
   tests/tests

.. toctree::
   :maxdepth: 1
   :caption: Migration

   migration/migration_gsplat
   migration/migration_inria

Citations
---------

.. bibliography::
   :style: unsrt
