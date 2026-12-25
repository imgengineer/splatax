# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Internals: the render functions, the operations behind them, and the back ends that implement them.

``ops`` picks the back end of every operation: ``pallas`` (Pallas Mosaic GPU), ``cute`` (CuTe DSL), or
``pure_jax``, the reference that runs on every device. Nothing in here is public API.
"""
