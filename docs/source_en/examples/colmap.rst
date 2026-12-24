Fit a COLMAP Capture
====================

.. currentmodule:: splatax

``splatax`` provides both a standalone training script designed for easy modification and
extension (``examples/simple_trainer.py``) and the fused zero-copy CLI trainer
(``splatax-train``) for reconstructing 3DGS, 2DGS, and 3DGUT scenes from COLMAP
captures.

Quick Training with ``splatax-train``
-------------------------------------

``splatax-train`` runs the full compiled :class:`splatax.training.Trainer` with fused
6-tensor :class:`SelectiveAdam`, exponential ``means_lr`` decay (to ``1.6e-6``, see
``--means-lr-final``), capacity bucketing, and 4-worker Grain streaming. Orbax checkpoints
(``--checkpoint-dir``) are optional:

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

``--strategy mcmc`` also applies the initialization and regularization of 3DGS-MCMC
(``--init-opacity 0.5 --init-scale 0.1 --opacity-reg 0.01 --scale-reg 0.01``) and adds
Gaussians up to ``--cap-max`` (default ``1000000``). Options given on the command line take
precedence. In Python, set these fields of :class:`splatax.training.TrainConfig` yourself, since
they do not depend on ``strategy``.

``--seed``, ``--sh-degree``, ``--antialiased`` (3DGS only), ``--absgrad``, ``--grow-grad2d``, and
``--prune-opa`` set the fields of :class:`splatax.training.TrainConfig` with the same names.
``--absgrad`` also raises the default of ``--grow-grad2d`` from 0.0002 to 0.0006, and
``--mode 2dgs`` that of ``--prune-opa`` from 0.005 to 0.05, as in gsplat. With
``--mode 2dgs``, ``--normal-loss-weight 0.05`` and ``--dist-loss-weight 0.01`` enable the
regularization of 2DGS, by default after steps 7000 and 3000 (``--normal-start-iter`` and
``--dist-start-iter``). ``--eval-steps`` also evaluates the validation views during training.

Images wider than 1600 pixels are reduced to that width unless ``--factor`` or ``--resolution`` is
given.

With ``--checkpoint-dir``, checkpoints are saved after the steps listed in ``--save-steps``
(default ``7000``) and after the last step. To resume, repeat the original command and add
``--resume-from results/garden/ckpts/step_007000``. Resuming fails if ``--normalize`` differs from
the original command, because the cameras would then not match the Gaussians.

With ``--deterministic``, which ``examples/simple_trainer.py`` also accepts, two runs on the
same data write bit-identical splats, at the cost of more GPU time per training step (about 29%
with 300,000 Gaussians at 1280×720 on an RTX 5090). The option supports 3DGS training, including
``--pose-opt`` and ``--post-processing ppisp``; ``--post-processing bilateral_grid`` is not
supported yet, and ``--depth-loss`` additionally requires
``XLA_FLAGS=--xla_gpu_deterministic_ops=true``. :ref:`deterministic-gradients` describes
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

   # Resume from an Orbax checkpoint: the original command plus --resume_from
   uv run python examples/simple_trainer.py \
       --data_dir /path/to/360_v2/garden --resolution 4 \
       --strategy mcmc --normalize --test_every 8 --max_steps 30000 \
       --checkpoint_dir results/garden/ckpts --compress_png \
       --resume_from results/garden/ckpts/step_007000

   # 2DGS standalone script. Normal consistency and distortion regularization start after
   # steps 7000 and 3000 by default, so a short run has to start them earlier
   uv run python examples/simple_trainer_2dgs.py --max_steps 500 \
       --normal_start_iter 50 --dist_start_iter 50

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

Reducing JIT compilation during densification
---------------------------------------------

``splatax-train`` and ``examples/benchmarks/eval_m360.py`` round the Gaussian count up to
geometric capacity buckets and compile the training step again only when the capacity changes.
``splatax-train --no-use-bucketing`` turns this off, and every change of the Gaussian count then
needs a new compilation. Without a compilation cache, compiling takes 209 s of the first 15,000
steps on Room (``--factor 4``), and 21 s with bucketing. Turning bucketing off does not save memory:
at 2.1M Gaussians on Garden (``--factor 4``), training reaches a peak of 3.29 GiB, and 2.67 GiB
with bucketing (both without the LPIPS network).

For scenes expected to grow to several million Gaussians, both commands accept
``--bucket-step 1048576``. Larger fixed steps reduce recompilation but increase padding and VRAM
usage. Prefer geometric buckets for small scenes or tight memory budgets. From Python, bucketing is
off by default. ``TrainConfig(use_bucketing=True)`` enables it, and ``bucket_step`` sets the step.

``splatax-train`` and ``examples/benchmarks/eval_m360.py`` keep the JAX persistent compilation
cache in ``~/.cache/splatax/jax`` (``$XDG_CACHE_HOME/splatax/jax``), so repeated runs on the same
machine load the kernels compiled for each capacity bucket instead of compiling them again
(garden ``default``: 30k steps in 89 s instead of 107 s, the first 7k in 17 s instead of 31 s).
The first run still compiles. Pass ``--no-compilation-cache`` or set
``SPLATAX_COMPILATION_CACHE=0`` to turn it off; set ``JAX_COMPILATION_CACHE_DIR`` to use another
directory. Only allow trusted users to write to the cache directory. From Python, call
:func:`splatax.utils.enable_compilation_cache` before training.

Higher-Order SH Optimizer Moment Compression (``--shN-moment-dtype``)
---------------------------------------------------------------------

Higher-order spherical harmonics (``shN``, 45 float32 values per Gaussian at ``sh_degree=3``)
dominate SelectiveAdam memory footprint and bandwidth. Configure ``TrainConfig.shN_moment_dtype``
or pass ``--shN-moment-dtype`` to ``splatax-train`` (also forwarded by
``examples/benchmarks/eval_m360.py``):

* ``float32`` *(default)*: Exact per-element FP32 first and second moments.
* ``bfloat16_row``: Recommended lossless default for 3DGS ``default`` training; stores ``m`` in
  BF16 (round-to-nearest-even) and exploits the rank-1 SH gradient outer product to keep a
  single FP32 scalar second moment ``v`` per Gaussian with shape ``(N, 1, 1)`` (no stochastic
  rounding required), preserving momentum smoothing on specular indoor scenes.
* ``rmsprop_row``: Lowest-VRAM option and best suited for tight memory budgets or heavy
  fixed-count runs (e.g. ``mcmc_3m``); drops the first moment ``m`` (zero-byte placeholder
  shape ``(N, 0, 1)``), keeps one FP32 scalar second moment ``v`` per Gaussian ``(N, 1, 1)``,
  and skips reading/writing ``shN`` weights for occluded/zero-gradient Gaussians (~12%–15%
  lower VRAM than ``bfloat16_row``, with ~0.1 dB lower mean PSNR on specular indoor scenes
  under ``default``).
* ``bfloat16``: Keeps per-element adaptive scaling with both ``m`` and ``v`` stored in BF16,
  using deterministic ``fmix32`` unbiased stochastic rounding on ``v`` to avoid ``beta2=0.999``
  decay stalling.

Optional Training Speed and Memory Controls
-------------------------------------------

The algorithmic speedups below are disabled by default (leaving baseline quality and Gaussian
counts unchanged) and are exposed uniformly on ``TrainConfig``, ``splatax-train``, and
``examples/benchmarks/eval_m360.py``:

* **Dynamic ``v_row`` Fisher-gated ``shN`` skip**: ``--shn-active-ratio`` (default ``1.0``, in
  ``(0, 1]``), ``--shn-active-start-iter`` (default ``15000``), and
  ``--shn-active-update-every`` (default ``500``). Values below ``1.0`` require
  ``--shN-moment-dtype bfloat16_row`` or ``rmsprop_row``. Reuses the per-Gaussian scalar second
  moment ``v_row`` to skip higher-order SH reads and weight updates for low-sensitivity diffuse
  Gaussians while still updating ``v_row`` so newly glossy Gaussians revive. ``evaluate()``,
  ``export()``, and ``eval_m360.py`` snapshots zero out inactive ``shN`` rows to match training.
  Only the Pallas backend supports it. The others warn and train ``shN`` of all Gaussians.
* **Importance-sampled tile backward**: ``--tile-bwd-keep-ratio`` (default ``1.0``, in
  ``(0, 1]``), ``--tile-bwd-start-iter`` (default ``0``), and ``--tile-bwd-stop-iter`` (default
  unset; e.g. ``28000`` for a full-image cooldown window). Retains 16x16 tiles by gradient L2
  norm (exact zero-cotangent early exit in 3DGS/2DGS backward is always active). With the
  ``default`` strategy, starting after densification (``15000``) avoids shifting Gaussian counts.
* **Discrete multi-resolution schedule**: ``--resolution-schedule`` (default empty; formatted as
  ``until_step:factor,...``, e.g. ``4000:4,10000:2``). Applies cached JIT box downsampling to
  target images alongside matching camera intrinsics (and sparse depth points when present).
* **Budgeted densification and post-densification pruning**: ``--grow-budget-max`` (quadratic
  Gaussian budget ceiling for ``DefaultStrategy`` enforced via on-device top-k
  ``grad2d / count``), ``--post-prune-every`` (default ``0``, disabled),
  ``--post-prune-stop-iter`` (default ``0``; must be ``> 0`` when pruning is enabled, typically
  ``24000``), and ``--post-prune-opa`` (default ``0.015``). Requires ``--strategy default`` and
  bucketing (``use_bucketing=True`` in Python).

.. code-block:: bash

   # Recommended balanced recipe (bfloat16_row + multi-resolution schedule + light post-pruning)
   uv run splatax-train /path/to/360_v2/garden --factor 4 --normalize --test-every 8 \
     --shN-moment-dtype bfloat16_row \
     --resolution-schedule 4000:4,10000:2 \
     --post-prune-every 3000 --post-prune-stop-iter 24000 --post-prune-opa 0.015 \
     --output results/garden_fast/splats.ply

   # Tightest VRAM with 70% exact shN sparsity (switch to rmsprop_row + 2.5M Gaussian cap)
   uv run splatax-train /path/to/360_v2/bicycle --factor 4 --normalize --test-every 8 \
     --shN-moment-dtype rmsprop_row --shn-active-ratio 0.30 \
     --resolution-schedule 4000:4,10000:2 --grow-budget-max 2500000 \
     --post-prune-every 3000 --post-prune-stop-iter 24000 \
     --output results/bicycle_compact/splats.ply

Interactive Viewer
------------------

Inspect an exported ``.ply`` scene in real time in a web browser with the built-in Viser
viewer:

.. code-block:: bash

   uv run splatax-view results/garden/splats.ply --scene /path/to/360_v2/garden --normalize
   # Or via the standalone viewer script
   uv run python examples/simple_viewer.py --ply results/garden/splats.ply --mode 3dgs

See :doc:`../tests/eval` for full Mip-NeRF 360 7-scene accuracy, memory, and timing tables.
