命令与性能剖析
==============

命令
----

安装 ``splatax`` 后会得到三个命令，选项用 ``--help`` 查看。

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - 命令
     - 用途
   * - ``splatax-train``
     - 在 COLMAP 场景上训练，评估留出的视角，保存检查点和 ``.ply`` 文件（:func:`splatax.train.main`）。见 :doc:`../examples/colmap`。
   * - ``splatax-view``
     - 在浏览器中显示 ``.ply`` 文件的颜色、深度或不透明度，支持 3DGS/2DGS（``--mode``）、抗锯齿（``--antialiased``）与 :mod:`splatax.inference` 高速 FP16 推理（``--fast-inference``）。``examples/simple_viewer.py`` 还支持 3DGUT。
   * - ``splatax-profile``
     - 对一次事先保存了参数的 :func:`splatax.render` 调用计时（:func:`splatax.profile.main`）。

环境变量
--------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - 变量
     - 含义
   * - ``SPLATAX_BACKEND``
     - ``auto``\ （默认）、``pallas``、``cute`` 或 ``jax``，见 :ref:`backends`。
   * - ``SPLATAX_COMPILATION_CACHE``
     - ``0`` 关闭 ``splatax-train`` 的持久编译缓存，其目录由 ``JAX_COMPILATION_CACHE_DIR`` 指定。见 :func:`splatax.train.enable_compilation_cache`。
   * - ``SPLATAX_LPIPS_WEIGHTS``
     - :class:`splatax.metrics.LPIPS` 的权重文件。
   * - ``SPLATAX_CAPTURE_RENDER``
     - 要保存参数的 :func:`splatax.render` 调用，见下文。
   * - ``SPLATAX_CAPTURE_DIR``
     - ``SPLATAX_CAPTURE_RENDER`` 为相对路径时，这些文件所在的目录。
   * - ``TIMEIT``
     - ``1`` 启用 :class:`splatax.profile.timeit` 计时器。

性能剖析
--------

.. py:module:: splatax.profile

``SPLATAX_CAPTURE_RENDER`` 在程序运行时保存 :func:`splatax.render` 的参数，``splatax-profile`` 重复该调用并报告耗时：

.. code-block:: bash

   # 保存脚本中第一次调用的参数
   SPLATAX_CAPTURE_RENDER=/tmp/capture:1 python render.py

   # 对该调用计时，默认包含梯度，--no-grad 则只计渲染
   SPLATAX_BACKEND=pallas splatax-profile --input /tmp/capture_p*_000000.pkl

.. autofunction:: capture_inputs

.. autoclass:: timeit

.. autodata:: profiler

.. autofunction:: main

版本
----

.. autodata:: splatax.version.__version__
