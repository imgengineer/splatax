# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Orbax-checkpoint persistence for splatax scenes and ``Trainer`` state."""

from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from flax import nnx
from jax import Array


def _is_prng_key(val: Any) -> bool:
    return isinstance(val, jax.Array) and jnp.issubdtype(val.dtype, jax.dtypes.prng_key)


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (bool, int, float, str)) or obj is None:
        return obj
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if is_dataclass(obj) and not isinstance(obj, type):
        return _to_jsonable(asdict(obj))
    return str(obj)


def _extract_optax_adam_arrays(opt_state: Any) -> dict[str, Any]:
    """Serialize Optax Adam/AdamW state (count, mu, nu) into a pure array tree."""
    # Optax chains states in tuples (e.g. (ScaleByAdamState, EmptyState) or
    # (ScaleByAdamState, ScaleByLearningRateState)).
    leaves = jax.tree_util.tree_leaves(opt_state)
    return {f"leaf_{i}": jnp.asarray(v) for i, v in enumerate(leaves)}


def _restore_optax_adam_state(template_state: Any, saved: dict[str, Any]) -> Any:
    """Restore an Optax optimizer state matching ``template_state`` pytree structure."""
    treedef = jax.tree_util.tree_structure(template_state)
    template_leaves = jax.tree_util.tree_leaves(template_state)
    if set(saved) != {f"leaf_{i}" for i in range(len(template_leaves))}:
        raise ValueError("Incompatible checkpoint optimizer tree")
    restored_leaves = []
    for i, template in enumerate(template_leaves):
        arr = jnp.asarray(saved[f"leaf_{i}"])
        if arr.shape != template.shape or arr.dtype != template.dtype:
            raise ValueError(f"Incompatible checkpoint optimizer leaf {i}")
        restored_leaves.append(arr)
    return jax.tree_util.tree_unflatten(treedef, restored_leaves)


def _strip_empty_arrays(
    tree: dict[str, Any],
    prefix: tuple[str, ...] = (),
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Separate zero-size arrays (unsupported by Orbax) into JSON-serializable shape/dtype specs."""
    cleaned: dict[str, Any] = {}
    empty_specs: dict[str, dict[str, Any]] = {}
    for k, v in tree.items():
        path_key = (*prefix, str(k))
        if isinstance(v, dict):
            sub_clean, sub_empty = _strip_empty_arrays(v, path_key)
            if sub_clean:
                cleaned[k] = sub_clean
            empty_specs.update(sub_empty)
        else:
            arr = jnp.asarray(v)
            if arr.size == 0:
                empty_specs["/".join(path_key)] = {
                    "shape": [int(d) for d in arr.shape],
                    "dtype": str(arr.dtype),
                }
            else:
                cleaned[k] = arr
    return cleaned, empty_specs


def _restore_empty_arrays(tree: dict[str, Any], empty_specs: dict[str, dict[str, Any]]) -> None:
    """Re-insert zero-size arrays into a restored nested dict from ``empty_specs``."""
    for dotted, spec in empty_specs.items():
        parts = dotted.split("/")
        cur = tree
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = jnp.zeros(tuple(spec["shape"]), dtype=jnp.dtype(spec["dtype"]))


def _check_checkpoint_target(path: Path, overwrite: bool) -> None:
    if path.is_symlink():
        raise FileExistsError(f"Refusing to replace a checkpoint through a symlink: {path}")
    if not path.exists():
        return
    if not overwrite:
        raise FileExistsError(f"Checkpoint directory already exists: {path}")
    if not path.is_dir():
        raise NotADirectoryError(path)
    entries = {entry.name for entry in path.iterdir()}
    if not entries:
        return
    if entries == {"metadata.json", "arrays"} and (path / "arrays").is_dir():
        metadata = path / "metadata.json"
        if metadata.is_file():
            payload = json.loads(metadata.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and payload.get("format") == "splatax_orbax_v1":
                return
    raise FileExistsError(f"Refusing to replace a non-checkpoint directory: {path}")


def save_checkpoint(
    path: str | Path,
    *,
    splats: dict[str, Any],
    step: int = 0,
    optimizers: dict[str, Any] | None = None,
    strategy_state: dict[str, Any] | None = None,
    aux_state: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    overwrite: bool = True,
) -> Path:
    """Save splat parameters, optimizer moments, strategy state, and aux modules via Orbax.

    Overwrite only replaces an empty directory or an existing splatax checkpoint
    containing no other top-level entries.

    Layout on disk::

        <path>/
          arrays/         # Orbax StandardCheckpointer array PyTree
          metadata.json   # step, scalars, PRNG key registry, config metadata
    """
    ckpt_dir = Path(path).absolute()
    _check_checkpoint_target(ckpt_dir, overwrite)

    splat_arrays: dict[str, Array] = {}
    for name, val in splats.items():
        arr = val.get_value() if isinstance(val, nnx.Variable) else jnp.asarray(val)
        splat_arrays[str(name)] = jnp.asarray(arr)

    opt_exp_avg: dict[str, Array] = {}
    opt_exp_avg_sq: dict[str, Array] = {}
    opt_steps: dict[str, int] = {}
    opt_lrs: dict[str, float] = {}
    if optimizers is not None:
        for name, opt in optimizers.items():
            if name not in splat_arrays:
                continue
            group = opt.param_groups[0]
            opt_lrs[str(name)] = float(group["lr"])
            p = group["params"][0]
            st = opt._ensure_state(p, splat_arrays[str(name)])
            opt_steps[str(name)] = int(st["step"])
            opt_exp_avg[str(name)] = jnp.asarray(st["exp_avg"])
            opt_exp_avg_sq[str(name)] = jnp.asarray(st["exp_avg_sq"])

    strategy_arrays: dict[str, Array] = {}
    strategy_scalars: dict[str, Any] = {}
    strategy_prng_keys: list[str] = []
    if strategy_state is not None:
        for k, v in strategy_state.items():
            if v is None:
                strategy_scalars[str(k)] = None
            elif _is_prng_key(v):
                strategy_arrays[str(k)] = jax.random.key_data(v)
                strategy_prng_keys.append(str(k))
            elif isinstance(v, (jax.Array, np.ndarray)):
                strategy_arrays[str(k)] = jnp.asarray(v)
            elif isinstance(v, (bool, int, float, str)):
                strategy_scalars[str(k)] = v

    array_tree: dict[str, Any] = {"splats": splat_arrays}
    if opt_exp_avg:
        array_tree["opt_exp_avg"] = opt_exp_avg
        array_tree["opt_exp_avg_sq"] = opt_exp_avg_sq
    if strategy_arrays:
        array_tree["strategy_arrays"] = strategy_arrays

    aux_tree: dict[str, Any] = {}
    if aux_state:
        for mod_name, mod_payload in aux_state.items():
            entry: dict[str, Any] = {}
            if "params" in mod_payload:
                entry["params"] = {str(k): jnp.asarray(v) for k, v in mod_payload["params"].items()}
            if "opt_state" in mod_payload and mod_payload["opt_state"] is not None:
                entry["opt_leaves"] = _extract_optax_adam_arrays(mod_payload["opt_state"])
            if entry:
                aux_tree[str(mod_name)] = entry
    if aux_tree:
        array_tree["aux"] = aux_tree

    cleaned_tree, empty_specs = _strip_empty_arrays(array_tree)
    meta_payload: dict[str, Any] = {
        "format": "splatax_orbax_v1",
        "step": int(step),
        "num_gaussians": int(splat_arrays["means"].shape[0]) if "means" in splat_arrays else 0,
        "opt_lrs": opt_lrs,
        "opt_steps": opt_steps,
        "strategy_scalars": _to_jsonable(strategy_scalars),
        "strategy_prng_keys": strategy_prng_keys,
        "aux_modules": sorted(aux_tree.keys()),
        "empty_arrays": empty_specs,
        "has_orbax_arrays": bool(cleaned_tree),
    }
    if metadata:
        meta_payload["metadata"] = _to_jsonable(metadata)

    # Finish both files on the destination filesystem before moving the previous checkpoint.
    ckpt_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ckpt_dir.parent, prefix=f".{ckpt_dir.name}-") as tmp:
        # The temporary directory is private (0700). Its subdirectory follows the umask.
        staged = Path(tmp) / ckpt_dir.name
        staged.mkdir()
        arrays_dir = staged / "arrays"
        if cleaned_tree:
            with ocp.StandardCheckpointer() as checkpointer:
                checkpointer.save(arrays_dir, cleaned_tree)
                checkpointer.wait_until_finished()
        else:
            arrays_dir.mkdir()
        (staged / "metadata.json").write_text(
            json.dumps(meta_payload, indent=2, sort_keys=True), encoding="utf-8"
        )
        if ckpt_dir.exists() or ckpt_dir.is_symlink():
            _check_checkpoint_target(ckpt_dir, overwrite)
            previous = ckpt_dir.rename(Path(f"{tmp}.previous"))
            try:
                staged.rename(ckpt_dir)
            except BaseException:
                previous.rename(ckpt_dir)
                raise
            shutil.rmtree(previous)
        else:
            staged.rename(ckpt_dir)
    return ckpt_dir


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load an Orbax checkpoint saved by :func:`save_checkpoint`.

    Returns a dictionary containing ``step``, ``splats``, ``opt_exp_avg``,
    ``opt_exp_avg_sq``, ``opt_steps``, ``opt_lrs``, ``strategy_state``, ``aux``, and ``metadata``.
    """
    ckpt_dir = Path(path).resolve()
    meta_path = ckpt_dir / "metadata.json"
    arrays_dir = ckpt_dir / "arrays"
    if not meta_path.exists() or not arrays_dir.exists():
        raise FileNotFoundError(
            f"Invalid splatax Orbax checkpoint at {ckpt_dir} (missing metadata.json or arrays/)"
        )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("has_orbax_arrays", True):
        # The default device takes the arrays of devices that do not exist here, for example those
        # of a GPU on a computer without one.
        args = ocp.args.StandardRestore(fallback_sharding=jnp.zeros(()).sharding)
        with ocp.Checkpointer(ocp.StandardCheckpointHandler()) as checkpointer:
            raw_tree = checkpointer.restore(arrays_dir, args=args)
    else:
        raw_tree = {}
    _restore_empty_arrays(raw_tree, meta.get("empty_arrays", {}))

    splats = {k: jnp.asarray(v) for k, v in raw_tree.get("splats", {}).items()}
    opt_exp_avg = {k: jnp.asarray(v) for k, v in raw_tree.get("opt_exp_avg", {}).items()}
    opt_exp_avg_sq = {k: jnp.asarray(v) for k, v in raw_tree.get("opt_exp_avg_sq", {}).items()}

    prng_keys = set(meta.get("strategy_prng_keys", []))
    strategy_state: dict[str, Any] = dict(meta.get("strategy_scalars", {}))
    for k, v in raw_tree.get("strategy_arrays", {}).items():
        arr = jnp.asarray(v)
        strategy_state[k] = jax.random.wrap_key_data(arr) if k in prng_keys else arr

    aux: dict[str, Any] = {}
    for mod_name, entry in raw_tree.get("aux", {}).items():
        aux_entry: dict[str, Any] = {}
        if "params" in entry:
            aux_entry["params"] = {k: jnp.asarray(v) for k, v in entry["params"].items()}
        if "opt_leaves" in entry:
            aux_entry["opt_leaves"] = {k: jnp.asarray(v) for k, v in entry["opt_leaves"].items()}
        aux[mod_name] = aux_entry

    return {
        "step": int(meta.get("step", 0)),
        "num_gaussians": int(meta.get("num_gaussians", 0)),
        "splats": splats,
        "opt_exp_avg": opt_exp_avg,
        "opt_exp_avg_sq": opt_exp_avg_sq,
        "opt_lrs": {k: float(v) for k, v in meta.get("opt_lrs", {}).items()},
        "opt_steps": {k: int(v) for k, v in meta.get("opt_steps", {}).items()},
        "strategy_state": strategy_state,
        "aux": aux,
        "metadata": dict(meta.get("metadata", {})),
    }


__all__ = [
    "load_checkpoint",
    "save_checkpoint",
]
