Training
========

.. py:module:: splatax.train

:mod:`splatax.train` trains Gaussians on posed images. The training state is an immutable pytree, and
a step is a function from one state to the next. Rendering, loss, gradients, optimizer and
statistics run in one compiled program, whose GPU kernels share their work.

.. code-block:: python

   from splatax import Cameras, Gaussians, io, train

   config = train.TrainConfig(max_steps=30_000, means_lr_final=1.6e-6)
   state = train.create_state(
       Gaussians.from_points(points, rgb, sh_degree=config.sh_degree),
       config,
       scene_scale=scene_scale,
   )
   for viewmats, Ks, images in batches:  # (C, 4, 4), (C, 3, 3), (C, H, W, 3)
       cameras = Cameras(viewmats, Ks, width=images.shape[2], height=images.shape[1])
       state, metrics = train.train_step(state, train.Batch(cameras, images))

   io.save("splats.ply", state.gaussians)

.. warning::

   ``train_step`` takes over the memory of the old state, so that large scenes need it only once.
   Its arrays cannot be used after the call. Continue with the returned state, and use
   ``state.gaussians`` or :func:`save_checkpoint` to keep something.

:func:`train_and_evaluate` is the loop behind the command ``splatax-train``, with image loading,
checkpoints and evaluation. :doc:`densify` describes how to write a loop of your own without this
module.

State and Steps
---------------

.. autofunction:: create_state

.. autofunction:: train_step

.. autoclass:: TrainState
   :members: gaussians

.. autoclass:: Batch

.. autoclass:: Metrics

.. autoclass:: AuxState

.. autoclass:: PairBuffer

.. autoclass:: PendingUpdates

Settings
--------

.. autoclass:: TrainConfig
   :members: fast, scaled_steps

.. autofunction:: parse_resolution_schedule_arg

.. autofunction:: parse_batch_schedule_arg

Evaluation and Checkpoints
--------------------------

.. autofunction:: evaluate

.. autofunction:: save_checkpoint

.. autofunction:: load_checkpoint

Training on a Data Set
----------------------

.. autofunction:: train_and_evaluate

.. autofunction:: enable_compilation_cache

.. autofunction:: main

Two-Stage Schedules
-------------------

.. autoclass:: TwoStageScheduler
   :members:

.. autoclass:: TwoStageScheduleStep
