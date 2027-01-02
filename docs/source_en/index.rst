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

*splatax* renders and trains Gaussian splats in **JAX**. Gaussians and cameras are immutable
pytrees, rendering is a pure function, and a training step maps one state to the next, so
``jax.jit``, ``jax.grad`` and Optax apply as in any other JAX program:

.. code-block:: python

   out = splatax.render(gaussians, cameras, RenderConfig(sh_degree=3))
   state, metrics = train.train_step(state, train.Batch(cameras, images))

It covers **3DGS**, **2DGS**, **3DGUT** with distorted and rolling-shutter cameras, **dynamic 4DGS**,
and **spinning LiDAR**. *splatax* is an independent implementation of the method introduced in *3D
Gaussian Splatting for Real-Time Radiance Field Rendering* :cite:p:`kerbl3Dgaussians`. It began as
a port of *gsplat* :cite:p:`ye2025gsplat`, and since v0.2.0 its API follows JAX and Flax instead.
:doc:`migration/migration_v02` lists what replaces the old names. Key features:

* **GPU Kernels for Each Generation of Hardware**: Rendering runs on **Pallas Mosaic GPU** kernels
  on Hopper and Blackwell (``sm_90+``), on **CuTe DSL** kernels on older NVIDIA GPUs, and in pure
  JAX on CPUs and for ``float64``. Both GPU backends have all operators. See :ref:`backends`.

* **Memory & Training Efficiency**: On the same NVIDIA RTX 5090 (Mip-NeRF 360, 7 scenes, 30k steps,
  lossless PNG), ``splatax v0.2.1`` (Pallas backend, default warm compilation cache) trains **10.20×
  faster overall** than ``gsplat 1.6.0`` (with ``fused-ssim`` and fused Adam; **0.73 h vs. 7.49 h**
  across all 70 runs; **0.65 h vs. 6.52 h** / **10.00×** across the 63-run subset). The default 3DGS
  configuration reaches **29.09 dB PSNR / 0.877 SSIM** in **0m32s** (**12.60×**) at **1.77 GB** peak
  VRAM (**61.7% less** than ``gsplat 1.6.0``'s 4.61 GB, **80.3% less** than Inria 3DGS's 8.95 GB),
  2DGS takes **0m35s** (**12.83×**) unregularized and **0m42s** (**11.81×**, **28.13 dB**)
  regularized, and ``mcmc (3M)`` reaches **29.96 dB / 0.894 SSIM**. See :doc:`tests/eval` for the
  complete 140-run same-GPU benchmark tables.

* **Compressed Inference (2,000–2,168 FPS 7-Scene Mean)**: :func:`splatax.inference.render` decodes
  Gaussians in ``float16``, or with 32 or 16 bytes for the spherical harmonics, in GPU registers.
  Across all 7 real Mip-NeRF 360 30k checkpoints on an RTX 5090, Pallas exceeds **2,000 FPS** in
  all 6 configurations with ``v0.1.7`` (**2,000–2,168 FPS** mean; up to **2,925 FPS** on ``bonsai``;
  **1.23×–1.42×** faster than CuTe). See :doc:`tests/eval`, :doc:`examples/large_scale`, and
  :doc:`tests/profile`.

* **Sensors and Methods**: **3DGS** (:cite:p:`kerbl3Dgaussians`), **2DGS** surfels
  (:cite:p:`huang20242dgs`), **AbsGS** (:cite:p:`ye2024absgs`), **Mip-Splatting** anti-aliasing
  (:cite:p:`yu2024mipsplatting`), **3DGS-MCMC** (:cite:p:`kheradmand2024mcmc`), **3DGUT** with
  distorted and rolling-shutter cameras (:cite:p:`wu20253dgut`), **spinning LiDAR**, **dynamic
  4DGS**, and rendering on several GPUs inside ``jax.shard_map``.

Installation
------------

*splatax* requires **Python >= 3.12**. On Linux with CUDA 13,
`uv <https://docs.astral.sh/uv/>`_ automatically installs ``jax[cuda13]>=0.12.2,<0.12.3``,
``grain>=0.2.19``, and ``orbax-checkpoint>=0.12.12``, with no ``flax`` or ``git`` required for
the core package. CUDA 13 needs NVIDIA driver 580 or newer. The GPU tests and benchmarks run on an
RTX 5090.

The CuTe DSL backend is optional: the ``cute`` extra installs ``nvidia-cutlass-dsl[cu13]>=4.9.0``,
which has a proprietary NVIDIA license. GPUs older than ``sm_90`` need it, as does
``SPLATAX_BACKEND=cute``. The Flax NNX module wrappers in :mod:`splatax.nn` are also optional via
the ``nn`` extra (pure-JAX functions in :mod:`splatax.nn` and :mod:`splatax.train` do not require
``flax``).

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
   pip install -e ".[nn]"     # With optional Flax NNX modules
   pip install -e ".[ncore]"  # With NVIDIA NCore v4 support

.. note::

   **CPU-only Linux**: macOS resolves CPU ``jax`` automatically. On Linux machines without
   an NVIDIA GPU, the CUDA dependencies can be skipped, and ``JAX_PLATFORMS=cpu`` forces the
   CPU platform at runtime:

   .. code-block:: bash

      pip install chex grain "jax>=0.12.2,<0.12.3" optax orbax-checkpoint pillow plyfile scipy viser
      pip install --no-deps -e .

   **Optional flax note**: ``flax 0.12.12`` on PyPI cannot yet be imported with JAX 0.12.2, so
   ``[tool.uv.sources]`` temporarily resolves the optional/dev ``flax`` extra from a fixed upstream
   commit (``uv sync --extra nn`` handles this automatically with ``git``). Core installation needs
   neither ``flax`` nor ``git``.

Quickstart
----------

Rendering
^^^^^^^^^

.. code-block:: python

   import jax
   import jax.numpy as jnp
   from splatax import Cameras, Gaussians, RenderConfig, render

   gaussians = Gaussians.from_points(points, rgb, sh_degree=3)  # (N, 3) and (N, 3) in [0, 1]
   cameras = Cameras(viewmats, Ks, width=1280, height=720)  # (C, 4, 4) world-to-camera, (C, 3, 3)

   out = render(gaussians, cameras, RenderConfig(depth="expected"))
   out.rgb, out.alpha, out.depth  # (C, 720, 1280, 3), (C, 720, 1280, 1), (C, 720, 1280, 1)

   # Gradients have the structure of the Gaussians.
   grads = jax.grad(lambda g: jnp.mean(jnp.abs(render(g, cameras).rgb - images)))(gaussians)

``RenderConfig(method="2dgs")`` renders surfels, and ``method="3dgut"`` renders distorted cameras,
rolling shutters and LiDARs. :doc:`apis/rendering` explains the use inside ``jax.jit``.

Training
^^^^^^^^

.. code-block:: python

   from splatax import io, train

   config = train.TrainConfig(sh_degree=3, max_steps=30_000, means_lr_final=1.6e-6)
   state = train.create_state(gaussians, config, scene_scale=scene_scale)
   for cameras, images in batches:
       state, metrics = train.train_step(state, train.Batch(cameras, images))
   io.save("splats.ply", state.gaussians)

The step contains rendering, loss, gradients and the optimizer in one compiled program, and densifies
the Gaussians between two steps. :doc:`apis/training` has the details, :doc:`apis/densify` shows a
training loop of your own with Optax, and ``splatax-train`` trains on a COLMAP scene from the command
line (:doc:`examples/colmap`).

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

   apis/rendering
   apis/inference
   apis/ops
   apis/training
   apis/densify
   apis/losses
   apis/nn
   apis/data
   apis/io
   apis/sensors
   apis/geometry
   apis/tools

.. toctree::
   :maxdepth: 1
   :caption: Tests & Benchmarks

   tests/eval
   tests/profile
   tests/tests

.. toctree::
   :maxdepth: 1
   :caption: Migration

   migration/migration_v02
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
