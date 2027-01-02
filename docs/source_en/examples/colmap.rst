Fit a COLMAP Capture
====================

.. currentmodule:: splatax

``splatax-train`` trains 3DGS, 2DGS, and 3DGUT scenes from COLMAP captures with the compiled step of
:mod:`splatax.train`. ``examples/simple_trainer.py`` is a training loop to modify.

Quick Training with ``splatax-train``
-------------------------------------

``splatax-train`` streams the images with four worker processes, lets the learning rate of the
positions decay to ``1.6e-6`` (``--means-lr-final``), and pads the Gaussians to capacity buckets.
Checkpoints (``--checkpoint-dir``) are optional:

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

Scaling a large training run
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``--steps-scaler`` (also ``--steps_scaler``) scales a training schedule as in gsplat.
For example, with twice as many training images, use a factor of 2 to sample each
image about as often.

.. code-block:: bash

   uv run splatax-train /path/to/large_scene --steps 30000 --steps-scaler 2 \
       --test-every 8 --eval-steps 7000 --save-steps 7000 \
       --checkpoint-dir results/large/ckpts --output results/large/splats.ply

This run trains for 60,000 steps, saving and evaluating at 14,000 and 60,000.
The default strategy refines every 200 steps after step 1,000 and before 30,000.
It resets opacity every 6,000 steps. The SH degree increases every 2,000 steps.

* Presets and explicit options are resolved first. Multiplication truncates towards zero.
  The factor defaults to 1 and must be finite and positive. At least one step must remain.
  Active intervals have a minimum of one step. Disabled intervals and negative MCMC noise
  cutoffs are preserved.
* Learning-rate endpoints, Gaussian limits, the validation split and the 2DGS regularization
  start steps stay unchanged. Resolution switches, post-densification pruning, the position
  learning-rate delay, SH row selection and tile sampling follow the scaled schedule.
* Resume with the same base steps and multiplier. Use the actual checkpoint path, such as
  ``results/large/ckpts/step_014000``. In Python,
  ``TrainConfig(max_steps=30000).scaled_steps(2)`` returns a new configuration.
  Pass actual save and evaluation steps when calling ``train_and_evaluate`` directly.

``--strategy fast`` also scales batch transitions and periodic pruning while preserving
the number of images per batch. With ``--strategy fast --fewer-gaussians --steps-scaler 3``,
training lasts 3,000 steps and the final pruning step is 2,250.

.. _fast-training:

Training within 1,000 Steps (``--strategy fast``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``--strategy fast`` reaches the quality of the default training of 30,000 steps in 1,000:

.. code-block:: bash

   uv run splatax-train /path/to/360_v2/garden \
       --factor 4 --normalize --test-every 8 \
       --strategy fast --output results/garden_fast.ply

The settings, which :meth:`splatax.train.TrainConfig.fast` returns, follow
`InstantGS <https://arxiv.org/abs/2612.29510>`_:

* Each step trains with four images, and with two in the last fifth of the steps
  (``TrainConfig.batch_schedule``). The images have a quarter of their width at first, and the full
  size after 60 % of the steps.
* The loss is 0.35 L1 + 0.65 (1 − SSIM) + 6 L2, with a window of 3 × 3 pixels for SSIM.
* :class:`splatax.densify.FastStrategy` splits Gaussians along their longest axis, and removes a
  quarter of them three times: those whose absence would change the loss least.
* The learning rates of the scales, rotations and higher spherical harmonics are higher, and that of
  the opacities falls during the training.
* A pixel ignores what lies behind once the transmittance falls to 0.1 %, instead of 0.01 %
  (``TrainConfig.min_transmittance``). The steps take 5 % less time, and the quality is the same.

With ``--steps``, all of these points in time scale. In the Mip-NeRF 360 evaluation, 2,000 steps
exceeded the quality of the default training. When a dataset has images of different sizes, each
multi-image step groups frames of the same size together.
On the GPU with bucketing, training usually reserves space for ``--cap-max`` Gaussians (2,500,000 by default)
to avoid recompiling when the scene grows. Each round of splits can at most double the count.
If the remaining rounds cannot reach the limit, training reserves only the attainable number
of rows rounded up to a multiple of 1,024. A lower limit can save memory on smaller scenes.

Using fewer Gaussians
"""""""""""""""""""""

Add ``--fewer-gaussians`` to ``--strategy fast`` to favor smaller models. The usual fast settings
stay unchanged. Compare both runs on the same held-out views, as smaller models can lose detail.

.. code-block:: bash

   uv run splatax-train /path/to/360_v2/garden --factor 4 --test-every 8 \
       --strategy fast --fewer-gaussians --output results/garden_fewer.ply

In Python use ``TrainConfig.fast(fewer_gaussians=True)``. A run of 1,000 steps starts at step 0.

* The threshold for a long-axis split rises from 0.00045 to 0.00055 and the limit on the number
  of Gaussians falls from 2.5 to 1.9 million. Override them with ``--grow-grad2d`` and ``--cap-max``.
* Training switches to half resolution at step 300 and full resolution at step 550. The loss is
  0.2 L1 + 0.8 (1 − SSIM) + 6 L2. Using larger images earlier helps retain detail and increases
  the number of pixels processed.
* The spherical harmonics gain a degree every 150 steps. The learning rates for degree zero and
  the higher degrees are 0.0035 and 0.0015 respectively. The final opacity learning rate is 0.02.
* After each prune at steps 200, 400 and 600, the next 100 steps penalize the entropy of visible
  opacities every other step, encouraging values near zero or one. The weight is 0.03.
  Disable it with ``--opacity-entropy 0``. This separate update after Adam leaves the reported
  loss and the second moments used for pruning unchanged at that step.
* At step 750, count the Gaussians with an opacity below 0.03 (``--post-prune-opa``) and
  remove that many Gaussians with the lowest scores. The score multiplies the importance
  estimate used for periodic pruning by the squared opacity. This can preserve faint Gaussians
  that affect the image. With ``--final-prune-metric opacity``, remove those below the threshold
  directly. The same rule applies without usable scores. If all are below the threshold, the
  most opaque Gaussian survives. The remaining Gaussians
  keep their optimizer moments for further training.

These times scale with ``--steps``. In Python, adjust the last prune with the ``FastStrategy``
fields ``final_prune_iter``, ``final_prune_opa`` and ``final_prune_metric``.

To compare both settings, run ``examples/benchmarks/bench_fast_training.py`` in separate
processes on an idle GPU with the same images and step count. It prepares the batches,
warms up once and measures the training loop. A separate warm-up precedes the per-view
rendering measurements. It then scores 8-bit RGB using PSNR, SSIM and pretrained AlexNet
LPIPS. All training images must fit in memory. Use ``--repeats 0`` for a single quality
check without timings.

.. code-block:: bash

   uv run python examples/benchmarks/bench_fast_training.py /path/to/360_v2/garden \
       --factor 4 --repeats 3 --fewer-gaussians --output-json results/garden_fewer.json

Both commands accept ``--cap-max`` to limit growth and ``--grow-grad2d`` to set the split
threshold. To compare the final pruning rules, add
``--post-prune-opa 0.04`` to ``--fewer-gaussians`` and run once with
``--final-prune-metric importance`` and once with ``--final-prune-metric opacity``.
The threshold sets how many rows to remove. Importance pruning can keep some Gaussians
below the threshold.

Other Options
^^^^^^^^^^^^^

``--strategy mcmc`` also applies the initialization and regularization of 3DGS-MCMC
(``--init-opacity 0.5 --init-scale 0.1 --opacity-reg 0.01 --scale-reg 0.01``) and adds
Gaussians up to ``--cap-max`` (default ``1000000``). Options given on the command line take
precedence. In Python, initial opacity and scale are arguments of
:meth:`splatax.Gaussians.from_points`, and ``opacity_reg`` and ``scale_reg`` fields of
:class:`splatax.train.TrainConfig`. They do not depend on its ``strategy``.

``--absgrad``, ``--grow-grad2d``, and ``--prune-opa`` set the fields of
:class:`splatax.densify.DefaultStrategy`. ``--absgrad`` also raises the default of ``--grow-grad2d`` from 0.0002 to 0.0006, and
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
same data write bit-identical splats, at the cost of more GPU time per training step (about 9% to
13% on an RTX 5090). The option supports 3DGS training, including ``--pose-opt``,
``--post-processing ppisp`` and ``--depth-loss``;
``--post-processing bilateral_grid`` is not supported yet. :ref:`deterministic-gradients` describes
its scope.

A Loop of Your Own: ``examples/simple_trainer.py``
--------------------------------------------------

``examples/simple_trainer.py`` writes the training step with :func:`splatax.render`, an Optax optimizer
and the strategies of :mod:`splatax.densify`, to change the loss, the data, or what is trained.
Without ``--data_dir``, it trains on a small scene that it renders itself:

.. code-block:: bash

   # COLMAP scene with DefaultStrategy and Bilateral Grid
   uv run python examples/simple_trainer.py \
       --data_dir /path/to/360_v2/garden --resolution 4 \
       --normalize --test_every 8 --max_steps 30000 \
       --means_lr_final 1.6e-6 --use_bilateral_grid \
       --result_dir results/garden --save_ply

   # 3DGS-MCMC, saved as compressed PNG files, with checkpoints
   uv run python examples/simple_trainer.py \
       --data_dir /path/to/360_v2/garden --resolution 4 \
       --strategy mcmc --normalize --test_every 8 --max_steps 30000 \
       --checkpoint_dir results/garden/ckpts --compress_png

   # Resume from a checkpoint: the original command plus --resume_from
   uv run python examples/simple_trainer.py \
       --data_dir /path/to/360_v2/garden --resolution 4 \
       --strategy mcmc --normalize --test_every 8 --max_steps 30000 \
       --checkpoint_dir results/garden/ckpts --compress_png \
       --resume_from results/garden/ckpts/step_007000.msgpack

   # 2DGS. Normal consistency and distortion regularization start after steps 7000 and 3000 by
   # default, so a short run has to start them earlier
   uv run python examples/simple_trainer.py --method 2dgs --max_steps 500 \
       --normal_start_iter 50 --dist_start_iter 50

Loading Images (``--cache-images``)
-----------------------------------

``splatax-train`` and ``examples/simple_trainer.py`` decode each training image once and keep it in the
memory of the host, up to :data:`splatax.data.DEFAULT_AUTO_CACHE_MAX_BYTES` (4 GiB) in total. A
training of 30,000 steps uses each image of a Mip-NeRF 360 scene more than 100 times, and decoding
it again takes longer than a training step of a small scene. On an AMD Ryzen 9 9950X3D that other
programs used as well, four worker processes decode about 500 images of 1558 × 1038 pixels per
second, while about 7,000 per second can be copied from memory.

* ``--cache-images auto`` / ``--cache_images auto`` *(default)*: Keeps the images if they fit into
  4 GiB, and streams them from disk otherwise.
* ``--cache-images true``: Keeps the images whatever their size.
* ``--cache-images false``: Streams the images from disk with ``--num-workers`` (4) processes.

The images are ``uint8`` arrays in CUDA ``pinned_host`` memory and take no GPU memory.

Reducing JIT compilation during densification
---------------------------------------------

``splatax-train`` and ``examples/benchmarks/eval_m360.py`` pad the arrays to a capacity, which more
Gaussians can fill without another compilation. On a GPU, the training does not have to wait for the
compilations of a larger capacity either:

* From the growth in the last refinement, the training estimates when the arrays will be full. If
  that is within 1,000 steps, other threads compile for the next capacity while the training goes
  on. It has room for the growth of 2,000 steps.
* The number of Gaussians that :class:`splatax.densify.MCMCStrategy` will add is known, so its arrays
  have room for all of them from the start.
* The same threads compile for other changes of the step, such as the start of a loss term, and for
  the next evaluation, up to 1,000 steps early.
* The compilation of the first step begins while the initial Gaussians are prepared.

Only the first step waits for its compilation. On Garden (``--factor 4``) with an empty compilation
cache, the first 5,000 steps take 23 s instead of 55 s, 31 s of which were compilations (on an RTX
5090 that other programs used as well).

``splatax-train --no-use-bucketing`` turns the padding off, and every change of the Gaussian count
then needs a new compilation. This does not save memory: at 2.1M Gaussians on Garden, training
reached a peak of 3.29 GiB without padding, and 2.67 GiB with it (both without the LPIPS network).

For scenes expected to grow to several million Gaussians, both commands accept
``--bucket-step 1048576``. Larger fixed steps reduce recompilation but increase padding and VRAM
usage. Prefer geometric buckets for small scenes or tight memory budgets.
:class:`splatax.train.TrainConfig` has the same settings, ``use_bucketing`` and ``bucket_step``.

``splatax-train`` and ``examples/benchmarks/eval_m360.py`` keep the JAX persistent compilation
cache in ``~/.cache/splatax/jax`` (``$XDG_CACHE_HOME/splatax/jax``), so repeated runs on the same
machine load the compiled programs instead of compiling them again. The first step on Garden then
takes 0.9 s instead of 2.1 s. Pass ``--no-compilation-cache`` or set
``SPLATAX_COMPILATION_CACHE=0`` to turn it off; set ``JAX_COMPILATION_CACHE_DIR`` to use another
directory. Only allow trusted users to write to the cache directory. From Python, call
:func:`splatax.train.enable_compilation_cache` before training.

Merged Updates of the Higher-Order SH (``--shN-update-every``)
--------------------------------------------------------------

The spherical harmonics coefficients of degree 1 and above (``shN``) are 45 of the 59 values of a
Gaussian. Updating them and their two moments in every step took most of its memory traffic. Their
gradient is the product of the three color gradients and the basis functions in the viewing
direction, so a step only stores the color gradients. Every 10 steps, one pass over the memory
applies the 10 Adam updates in their order, each with its own learning rate. On an RTX 5090, the
kernels of a step on Garden (4.3M Gaussians) take 1.66 ms instead of 2.09 ms, and those of a step
on Counter (1.2M) 0.91 ms instead of 1.02 ms. PSNR, SSIM, and LPIPS after 30,000 steps on the seven
Mip-NeRF 360 scenes differ by no more than between two runs.

* The steps in between render coefficients that are up to 9 steps old.
* The gradients that wait take 61 bytes per Gaussian, in addition to 292 bytes for the parameters and
  their moments.
* Evaluations, checkpoints, and ``state.gaussians`` include the updates that wait. For this, they need
  a copy of ``shN`` and its moments, except after a multiple of 10 steps, when nothing waits.
* ``--shN-update-every N`` or ``TrainConfig.shN_update_every`` sets another number of steps up to 32, and
  1 updates the coefficients in every step. With ``C`` images per step, the gradients of each have to
  wait, so that ``N // C`` steps share an update. Steps on the CPU always update the coefficients.

Storage of the Model (``--storage``)
------------------------------------

The steps compute with float32, but the arrays that wait between them can be shorter. On a large
scene, the GPU spends more than half of a step on reading and writing the model, so this also makes
the training faster. ``--storage`` of ``splatax-train`` and ``examples/benchmarks/eval_m360.py``, or
``TrainConfig.storage``, selects the types. The sizes are those of a Gaussian with harmonics of degree
3 and its two Adam moments:

* ``compact`` *(default, 292 bytes)*: The 45 coefficients of ``shN`` as float16, each with both
  moments together in 16 bits, the other 14 parameters as float32, and their moments as bfloat16.
* ``float32`` *(708 bytes)*: Rounds nothing. The quality is the same.
* ``rmsprop_row`` *(206 bytes)*: As ``compact``, but ``shN`` has only one float32 second moment per
  Gaussian and no first moments. It suits tight memory budgets and heavy fixed-count runs (e.g.
  ``mcmc_3m``), and ``--shn-active-ratio`` below needs it. The mean PSNR on specular indoor scenes is
  about 0.1 dB lower under ``default``.

Of the 16 bits for both moments, 10 are for the second one, with 16 steps for each factor of two, and
6 for the ratio of the first one to the root of the second, which is the size of a step of Adam.

An update can be smaller than the distance of two neighbors in the shorter type. The coefficients,
the second moments, and the ratios are therefore rounded up or down at random, with the probabilities
that keep their mean, by a hash (``fmix32``) of the seed and the step. ``state.gaussians`` and exported
files are always float32. A checkpoint can be resumed with another storage, which converts its arrays.

Optional Training Speed and Memory Controls
-------------------------------------------

The algorithmic speedups below are disabled by default (leaving baseline quality and Gaussian
counts unchanged). ``splatax-train`` and ``examples/benchmarks/eval_m360.py`` have them as options,
and :class:`splatax.train.TrainConfig` and :class:`splatax.densify.DefaultStrategy` as fields:

* **Dynamic ``v_row`` Fisher-gated ``shN`` skip**: ``--shn-active-ratio`` (default ``1.0``, in
  ``(0, 1]``), ``--shn-active-start-iter`` (default ``15000``), and
  ``--shn-active-update-every`` (default ``500``). Values below ``1.0`` require
  ``--storage rmsprop_row``. Reuses the per-Gaussian scalar second
  moment ``v_row`` to skip higher-order SH reads and weight updates for low-sensitivity diffuse
  Gaussians while still updating ``v_row`` so newly glossy Gaussians revive. Evaluation and
  ``state.gaussians`` set the skipped rows to zero as the training does.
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
  ``24000``), and ``--post-prune-opa`` (default ``0.015``). Requires ``--strategy default``.

.. code-block:: bash

   # Recommended balanced recipe (multi-resolution schedule + light post-pruning)
   uv run splatax-train /path/to/360_v2/garden --factor 4 --normalize --test-every 8 \
     --resolution-schedule 4000:4,10000:2 \
     --post-prune-every 3000 --post-prune-stop-iter 24000 --post-prune-opa 0.015 \
     --output results/garden_fast/splats.ply

   # Tightest VRAM with 70% exact shN sparsity (switch to rmsprop_row + 2.5M Gaussian cap)
   uv run splatax-train /path/to/360_v2/bicycle --factor 4 --normalize --test-every 8 \
     --storage rmsprop_row --shn-active-ratio 0.30 \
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
