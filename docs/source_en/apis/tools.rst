Commands and Profiling
======================

Commands
--------

Installing ``splatax`` adds three commands. Each of them lists its options with ``--help``.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Command
     - Task
   * - ``splatax-train``
     - Trains on a COLMAP scene, evaluates the held-out views, and saves checkpoints and a ``.ply``
       file (:func:`splatax.train.main`). See :doc:`../examples/colmap`.
   * - ``splatax-view``
     - Shows a ``.ply`` file in the browser: colors, depths, or opacities, with 3DGS/2DGS
       (``--mode``), antialiasing (``--antialiased``), and :mod:`splatax.inference` FP16 fast
       rendering (``--fast-inference``). ``examples/simple_viewer.py`` also supports 3DGUT.
   * - ``splatax-profile``
     - Times a call of :func:`splatax.render` whose arguments were saved before
       (:func:`splatax.profile.main`).

Environment Variables
---------------------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Variable
     - Meaning
   * - ``SPLATAX_BACKEND``
     - ``auto`` (default), ``pallas``, ``cute`` or ``jax``, see :ref:`backends`.
   * - ``SPLATAX_COMPILATION_CACHE``
     - ``0`` turns off the persistent compilation cache of ``splatax-train``. ``JAX_COMPILATION_CACHE_DIR``
       selects its directory. See :func:`splatax.train.enable_compilation_cache`.
   * - ``SPLATAX_LPIPS_WEIGHTS``
     - File with the weights of :class:`splatax.metrics.LPIPS`.
   * - ``SPLATAX_CAPTURE_RENDER``
     - Calls of :func:`splatax.render` whose arguments are saved, see below.
   * - ``SPLATAX_CAPTURE_DIR``
     - Directory for these files, if the path in ``SPLATAX_CAPTURE_RENDER`` is relative.
   * - ``TIMEIT``
     - ``1`` turns on the timers of :class:`splatax.profile.timeit`.

Profiling
---------

.. py:module:: splatax.profile

``SPLATAX_CAPTURE_RENDER`` saves the arguments of :func:`splatax.render` in a running program, and
``splatax-profile`` repeats the call and reports its duration:

.. code-block:: bash

   # Save the arguments of the first call of a script
   SPLATAX_CAPTURE_RENDER=/tmp/capture:1 python render.py

   # Time the call, with gradients unless --no-grad is given
   SPLATAX_BACKEND=pallas splatax-profile --input /tmp/capture_p*_000000.pkl

.. autofunction:: capture_inputs

.. autoclass:: timeit

.. autodata:: profiler

.. autofunction:: main

Version
-------

.. autodata:: splatax.version.__version__
