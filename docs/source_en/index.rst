splatax
=======

.. image:: ../source/assets/splatax-logo.svg
   :class: only-light
   :width: 380
   :align: center
   :alt: splatax

.. image:: ../source/assets/splatax-logo-dark.svg
   :class: only-dark
   :width: 380
   :align: center
   :alt: splatax

Overview
--------

*splatax* is an open-source **JAX**, **Flax NNX**, **Pallas Mosaic GPU**, and
**NVIDIA CUTLASS CuTe DSL** library for accelerated differentiable rasterization of
Gaussians, supporting **3DGS**, **2DGS**, **3DGUT / Eval3D**, **dynamic 4DGS**, and
**spinning LiDAR**.

*splatax* is an independent implementation, built on XLA / JAX and CUDA 13, of the method
introduced in *3D Gaussian Splatting for Real-Time Radiance Field Rendering*
:cite:p:`kerbl3Dgaussians`. Its public API is modeled on *gsplat* :cite:p:`ye2025gsplat`
and is compatible with ``gsplat 1.6.0``. Key features:

* **Three-Tier Standalone Backend Dispatch** (``@jax.jit``): Automatically selects
  one complete backend by device architecture without cross-GPU per-op fallback:
  **Pallas Mosaic GPU** (``splatax.pallas``, complete operator suite on Hopper/Blackwell
  ``sm_90+``) → **CuTe DSL** (``splatax.kernels``, complete operator suite on pre-Hopper
  NVIDIA GPUs) → **Pure JAX** (``splatax._impl``, CPU and ``float64`` reference). The
  backend can be selected explicitly at runtime through the
  ``SPLATAX_BACKEND=auto|pallas|cute|jax`` environment variable.

* **Memory & Training Efficiency**: On the same NVIDIA RTX 5090 (Mip-NeRF 360, 7 scenes,
  30k steps, lossless PNG), ``splatax v0.1.8`` (Pallas backend, default warm compilation
  cache) trains **5.58× faster overall** than ``gsplat 1.6.0`` (with ``fused-ssim`` and fused Adam;
  **1.34 h vs. 7.49 h** across all 70 runs; **1.19 h vs. 6.52 h** / **5.48×** across the 63-run
  subset). The default 3DGS configuration reaches **29.21 dB PSNR / 0.878 SSIM** in **1m02s**
  (**6.40×**) at **3.07 GB** peak VRAM (**33.3% less** than ``gsplat 1.6.0``'s 4.61 GB, **65.7%
  less** than Inria 3DGS's 8.95 GB), 2DGS takes **1m03s** (**7.05×**) unregularized and
  **1m19s** (**6.35×**, **28.14 dB**) regularized, and ``mcmc (3M)`` reaches **29.97 dB / 0.894
  SSIM**. See :doc:`tests/eval` for the complete 140-run same-GPU benchmark tables.

* **Zero-Unpack Compressed Inference (2,000–2,168 FPS 7-Scene Mean)**: ``GaussianInferenceScene`` and
  ``GaussianInferenceRenderer`` decode FP16 / ``32b`` / ``16b`` YCoCg SH3 bitstreams
  directly in GPU registers on both Pallas Mosaic GPU and CuTe DSL. Across all 7 real
  Mip-NeRF 360 30k checkpoints on RTX 5090, Pallas exceeds **2,000 FPS** across all 6
  configurations with ``v0.1.7`` (**2,000–2,168 FPS** mean; up to **2,925 FPS** on ``bonsai``; **1.23×–1.42×**
  faster than CuTe). See :doc:`tests/eval`, :doc:`examples/large_scale`, and :doc:`tests/profile`.

* **Sensor & Modality Coverage**: Supports **3DGS** (:cite:p:`kerbl3Dgaussians`),
  **2DGS** surfels (:cite:p:`huang20242dgs`), **AbsGS** (:cite:p:`ye2024absgs`),
  **Mip-Splatting** anti-aliasing (:cite:p:`yu2024mipsplatting`), **3DGS-MCMC**
  (:cite:p:`kheradmand2024mcmc`), **3DGUT / Eval3D** distorted & rolling-shutter cameras
  (:cite:p:`wu20253dgut`), **spinning LiDAR**, **dynamic 4DGS**, and multi-GPU
  ``distributed=True`` rasterization.

Installation
------------

*splatax* requires **Python >= 3.12**. On Linux with CUDA 13,
`uv <https://docs.astral.sh/uv/>`_ automatically installs ``jax[cuda13]>=0.12.1,<0.12.2``,
``flax>=0.12.12``, ``grain>=0.2.19``, and ``orbax-checkpoint>=0.12.12``. CUDA 13 needs NVIDIA
driver 580 or newer. The GPU tests and benchmarks run on an RTX 5090.

The CuTe DSL backend is optional: the ``cute`` extra installs ``nvidia-cutlass-dsl[cu13]>=4.9.0``,
which has a proprietary NVIDIA license. GPUs older than ``sm_90`` need it, as does
``SPLATAX_BACKEND=cute``.

To install *splatax* from source:

.. code-block:: bash

   git clone https://github.com/imgengineer/splatax.git
   cd splatax

   # Default install (CUDA 13 + Pallas Mosaic GPU)
   uv sync

   # Optional: include the CuTe DSL backend
   uv sync --extra cute

   # Optional: include the CuTe DSL backend, NVIDIA NCore v4 dataset support, and dev tools
   uv sync --extra cute --extra ncore --group dev

Alternatively, install in editable mode with ``pip``:

.. code-block:: bash

   pip install -e .           # Default install (CUDA 13 + Pallas Mosaic GPU)
   pip install -e ".[cute]"   # With the CuTe DSL backend
   pip install -e ".[ncore]"  # With NVIDIA NCore v4 support

.. note::

   **CPU-only Linux**: macOS resolves CPU ``jax`` automatically. On Linux machines without
   an NVIDIA GPU, the CUDA dependencies can be skipped, and ``JAX_PLATFORMS=cpu`` forces the
   CPU platform at runtime:

   .. code-block:: bash

      pip install chex flax grain "jax>=0.12.1,<0.12.2" optax orbax-checkpoint pillow plyfile scipy viser
      pip install --no-deps -e .

   **JAX version**: JAX 0.12.2 is not supported yet, because ``flax 0.12.12``, the latest
   release, cannot be imported with it.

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
       means_lr_final=1.6e-6,  # exponential decay of the position learning rate
       use_bucketing=True,
       cache_images=False,  # 4-worker Grain DataLoader streaming by default
       num_workers=4,
   )
   trainer = Trainer(scene, config=config)
   metrics = trainer.train_step(step=0, viewmats=viewmats, Ks=Ks, target_rgb=target_rgb)

CLI Entrypoints
^^^^^^^^^^^^^^^

Installing ``splatax`` provides three CLI commands:

* ``splatax-train`` — End-to-end COLMAP trainer (3DGS / 2DGS / 3DGUT, Default / MCMC,
  Orbax checkpoints, PLY export, Grain 4-worker DataLoader).
* ``splatax-view`` — Interactive real-time Viser viewer for 3DGS ``.ply`` models (RGB,
  Expected Depth, and Alpha display modes); the ``3dgs``, ``2dgs``, ``3dgut``, and compressed
  ``inference`` modes are provided by ``examples/simple_viewer.py``.
* ``splatax-profile`` — Rasterization profiler that replays captured ``rasterization()`` /
  ``rasterization_2dgs()`` inputs and reports the mean latency (backward pass included by
  default).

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
   apis/sensors
   apis/geometry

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

.. toctree::
   :maxdepth: 1
   :caption: Development

   developer

Citations
---------

.. bibliography::
   :style: unsrt
