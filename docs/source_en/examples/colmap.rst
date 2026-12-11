Fit a COLMAP Capture
====================

.. currentmodule:: splatax

``splatax`` provides both a standalone training script designed for easy modification and
extension (``examples/simple_trainer.py``) and the fused zero-copy CLI trainer
(``splatax-train``) for reconstructing 3DGS, 2DGS, and 3DGUT scenes from COLMAP
captures.

Quick Training with ``splatax-train``
-------------------------------------

``splatax-train`` runs the full compiled :class:`splatax.training.Trainer` with
quarter-octave capacity bucketing, fused 6-tensor :class:`SelectiveAdam`, exponential
``means_lr`` decay, optional Orbax checkpoints, and 4-worker Grain streaming:

.. code-block:: bash

   # 3DGS Default on a Mip-NeRF 360 scene (e.g., garden at 4x downscale)
   uv run splatax-train /path/to/360_v2/garden \
       --factor 4 --normalize --test-every 8 \
       --mode 3dgs --strategy default \
       --means-lr-final 1.6e-6 \
       --steps 30000 \
       --checkpoint-dir results/garden/ckpts \
       --output results/garden/splats.ply

   # 3DGS-MCMC with appearance compensation (Bilateral Grid or PPISP) and pose optimization
   uv run splatax-train /path/to/360_v2/garden \
       --factor 4 --normalize --test-every 8 \
       --strategy mcmc --post-processing bilateral_grid --pose-opt \
       --steps 30000 --output results/garden_mcmc.ply

   # 2DGS surfel reconstruction
   uv run splatax-train /path/to/360_v2/garden \
       --factor 4 --normalize --test-every 8 \
       --mode 2dgs --steps 30000 --output results/garden_2dgs.ply

   # 3DGS with bitwise-reproducible gradients
   uv run splatax-train /path/to/360_v2/garden \
       --factor 4 --normalize --test-every 8 \
       --deterministic --steps 30000 --output results/garden_det.ply

With ``--deterministic``, which ``examples/simple_trainer.py`` also accepts, two runs on the
same data write bit-identical splats, at the cost of about 8% more GPU time per training step.
The option supports 3DGS training, including ``--pose-opt`` and ``--post-processing ppisp``;
``--post-processing bilateral_grid`` is not supported yet, and ``--depth-loss`` additionally
requires ``XLA_FLAGS=--xla_gpu_deterministic_ops=true``. :ref:`deterministic-gradients` describes
its scope.

Standalone ``examples/simple_trainer.py``
-----------------------------------------

For research prototyping, run ``examples/simple_trainer.py``. Omitting
``--data_dir`` runs a self-contained synthetic multi-view scene:

.. code-block:: bash

   # COLMAP scene with DefaultStrategy and Bilateral Grid
   uv run python examples/simple_trainer.py \
       --data_dir /path/to/360_v2/garden --resolution 4 \
       --normalize --test_every 8 --max_steps 30000 \
       --means_lr_final 1.6e-6 --use_bilateral_grid \
       --result_dir results/garden --save_ply

   # 3DGS-MCMC + PNG compression export + Orbax checkpoint save
   uv run python examples/simple_trainer.py \
       --data_dir /path/to/360_v2/garden --resolution 4 \
       --strategy mcmc --normalize --test_every 8 --max_steps 30000 \
       --checkpoint_dir results/garden/ckpts --compress_png

   # Resume from an Orbax checkpoint
   uv run python examples/simple_trainer.py \
       --data_dir /path/to/360_v2/garden --resolution 4 \
       --resume_from results/garden/ckpts/step_007000 --max_steps 30000

   # 2DGS standalone script (normal consistency + distortion regularization)
   uv run python examples/simple_trainer_2dgs.py --max_steps 500

Data Loading Options (Grain 4-Worker Streaming vs. Host Cache)
--------------------------------------------------------------

``splatax-train`` and ``examples/simple_trainer.py`` both use
``grain.samplers.IndexSampler`` + ``grain.DataLoader`` and default to **4 multiprocessing
workers** that stream and decode images without caching them in Host RAM or GPU VRAM:

* ``--num-workers 4`` / ``--num_workers 4`` *(default)*: Streams and decodes images from
  disk across 4 worker processes in parallel with GPU training.
* ``--cache-images true`` / ``--cache_images true``: Pre-decodes compact ``uint8`` RGB
  images into CUDA ``pinned_host`` memory (no GPU VRAM usage) for repeated multi-epoch runs.
* ``--cache-images auto``: Automatically caches in ``pinned_host`` when estimated decoded
  size fits under ``DEFAULT_AUTO_CACHE_MAX_BYTES`` (4 GiB), otherwise streams from disk.

Higher-Order SH Optimizer Moment Compression (``--shN-moment-dtype``)
---------------------------------------------------------------------

Higher-order spherical harmonics (``shN``, 45 float32 values per Gaussian at ``sh_degree=3``)
dominate SelectiveAdam memory footprint and bandwidth. Configure ``TrainConfig.shN_moment_dtype``
or pass ``--shN-moment-dtype`` to ``splatax-train`` (also forwarded by
``examples/benchmarks/eval_m360.py``):

* ``float32`` *(default)*: Exact per-element FP32 first and second moments.
* ``rmsprop_row``: Lowest VRAM and fastest option; drops the first moment ``m`` (zero-byte
  placeholder shape ``(N, 0, 1)``), keeps one FP32 scalar second moment ``v`` per Gaussian
  ``(N, 1, 1)``, and skips reading/writing ``shN`` weights for occluded/zero-gradient Gaussians.
* ``bfloat16_row``: Recommended when retaining momentum; stores ``m`` in
  BF16 (round-to-nearest-even) and exploits the rank-1 SH gradient outer product to keep a
  single FP32 scalar second moment ``v`` per Gaussian with shape ``(N, 1, 1)`` (no stochastic
  rounding required).
* ``bfloat16``: Keeps per-element adaptive scaling with both ``m`` and ``v`` stored in BF16,
  using deterministic ``fmix32`` unbiased stochastic rounding on ``v`` to avoid ``beta2=0.999``
  decay stalling.

Interactive Viewer
------------------

Inspect an exported ``.ply`` scene in real time in a web browser with the built-in Viser
viewer:

.. code-block:: bash

   uv run splatax-view results/garden/splats.ply --scene /path/to/360_v2/garden
   # Or via the standalone viewer script
   uv run python examples/simple_viewer.py --ply results/garden/splats.ply --mode 3dgs

See :doc:`../tests/eval` for full Mip-NeRF 360 7-scene accuracy, memory, and timing tables.
