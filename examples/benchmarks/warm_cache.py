#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Fill the persistent JAX compilation cache before timing training with ``eval_m360.py``.

Trains each configuration and scene with the settings of ``eval_m360.py``, but only until 500 steps
after densification ends. By then, the training steps that a 30k run needs are compiled and cached.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from eval_m360 import CONFIGS, DEFAULT_CONFIGS, SCENES, run_train

from splatax.train import enable_compilation_cache


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS, choices=list(CONFIGS))
    ap.add_argument("--scenes", nargs="+", default=SCENES, choices=SCENES)
    ap.add_argument("--data-root", type=Path, default=Path("data/360_v2"))
    args = ap.parse_args()

    if len(args.configs) == len(args.scenes) == 1:
        enable_compilation_cache()
        strat = CONFIGS[args.configs[0]]["strategy"]
        stop_step = None if strat == "fast" else (25_500 if strat == "mcmc" else 15_500)
        with tempfile.TemporaryDirectory() as out_dir:
            run_train(
                args.configs[0],
                args.scenes[0],
                args.data_root,
                Path(out_dir),
                stop_step=stop_step,
            )
        return
    for config in args.configs:  # one process per run, as in eval_m360.py
        for scene in args.scenes:
            cmd = [sys.executable, __file__, "--configs", config, "--scenes", scene]
            subprocess.run([*cmd, "--data-root", str(args.data_root)], check=True)


if __name__ == "__main__":
    main()
