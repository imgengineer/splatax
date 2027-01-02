# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoints of the training."""

from __future__ import annotations

import dataclasses
import json
import math
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp

from .._src.numerics import pack_moments, unpack_moments
from ..densify import DefaultStrategy, FastStrategy, MCMCStrategy
from ..densify._padding import resized
from ..gaussians import Gaussians
from ._config import TrainConfig, current_sh_degree
from ._pairs import PairBuffer, empty_record
from ._pending import PendingUpdates
from ._state import (
    AuxState,
    TrainState,
    array_device,
    empty_stats,
    first_capacity,
    from_dict,
    place_state,
    stored_shapes,
    to_dict,
    up_to_date,
    uses_radii,
    uses_stats,
)

_FORMAT = "splatax_orbax_v1"


def save_checkpoint(path: str | Path, state: TrainState, *, overwrite: bool = True) -> Path:
    """Save the training with Orbax, to continue it with :func:`load_checkpoint`.

    Args:
        path: Directory to create.
        state: State of the training.
        overwrite: Whether to replace a checkpoint at ``path``. Only an empty directory or a
            checkpoint without other files is replaced, once the new one is complete.

    Returns:
        The absolute path of the directory. ``arrays/`` holds the arrays, and ``metadata.json`` the
        settings and all other values.
    """
    directory = Path(path).absolute()
    _check_checkpoint_target(directory, overwrite)
    state = up_to_date(state)
    config, step, n = state.config, int(state.step), int(state.num_gaussians)

    def unpadded(arrays: Mapping[str, Any]) -> dict[str, np.ndarray]:
        return {name: np.asarray(x)[:n] for name, x in arrays.items()}

    stats = {name: getattr(state.stats, name) for name in _used_stats(config, step)}
    tree: dict[str, Any] = {
        "splats": unpadded(to_dict(state.params)),
        "opt_exp_avg": unpadded(to_dict(state.exp_avg)),
        "opt_exp_avg_sq": unpadded(to_dict(state.exp_avg_sq)),
        "strategy_arrays": {
            **unpadded(stats),
            "_rng_key": np.asarray(jax.random.key_data(state.key)),
        },
        "aux": {
            name: {"params": jax.tree.map(np.asarray, params), "opt_leaves": _leaves(opt_state)}
            for name, (params, opt_state) in _aux_entries(state).items()
        },
    }
    if state.extras:
        tree["aux"]["extras"] = {"params": unpadded(state.extras)}
    arrays, empty_arrays = _strip_empty_arrays(tree)
    metadata = {
        "format": _FORMAT,
        "step": step - 1,
        "num_gaussians": n,
        "strategy_scalars": {"_budget_init_n": state.stats.num_initial},
        "strategy_prng_keys": ["_rng_key"],
        "empty_arrays": empty_arrays,
        "metadata": {
            "strategy": _strategy_name(state),
            "scene_scale": state.scene_scale,
            "shn_v_thr": float(state.shn_threshold),
            "sorted_at": int(state.sorted_at),
            "pair_buffer": [int(state.pairs.size), int(state.pairs.demand)],
            "config": dataclasses.asdict(config),
        },
    }

    # Finish both files on the destination filesystem before moving the previous checkpoint.
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent, prefix=f".{directory.name}-") as tmp:
        # The temporary directory is private (0700). Its subdirectory follows the umask.
        staged = Path(tmp) / directory.name
        staged.mkdir()
        with ocp.StandardCheckpointer() as checkpointer:
            checkpointer.save(staged / "arrays", arrays)
            checkpointer.wait_until_finished()
        (staged / "metadata.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True, default=_to_json), encoding="utf-8"
        )
        if directory.exists() or directory.is_symlink():
            _check_checkpoint_target(directory, overwrite)
            previous = directory.rename(Path(f"{tmp}.previous"))
            try:
                staged.rename(directory)
            except BaseException:
                previous.rename(directory)
                raise
            shutil.rmtree(previous)
        else:
            staged.rename(directory)
    return directory


def load_checkpoint(path: str | Path, state: TrainState) -> TrainState:
    """Continue a training that :func:`save_checkpoint` has saved.

    Args:
        path: Directory of the checkpoint.
        state: State of :func:`create_state` for this training. The result has its settings, which
            may differ from the saved ones, except for those that decide which arrays there are.
            Arrays in another ``TrainConfig.storage`` are converted. Its own arrays only tell the
            expected shapes and the device.

    Returns:
        The saved state, including the size of the scene.
    """
    file = _read(Path(path).resolve())
    config, scalars, metadata = state.config, file["strategy_scalars"], file["metadata"]
    saved_config = metadata.get("config", {})
    strategy = metadata.get("strategy", saved_config.get("strategy"))
    if strategy not in (None, _strategy_name(state)):
        raise ValueError(
            f"The checkpoint was trained with the strategy {strategy!r}, not "
            f"{_strategy_name(state)!r}"
        )
    normalize = saved_config.get("normalize", metadata.get("normalize"))
    if None not in (normalize, config.normalize) and normalize != config.normalize:
        raise ValueError(
            f"The checkpoint was trained with normalize={normalize}, this run has "
            f"normalize={config.normalize}, so its cameras are in another coordinate frame"
        )

    # Every array needs the shape and type that the compiled step expects.
    n, sh_degree = file["num_gaussians"], current_sh_degree(config, file["step"])
    rows = jax.tree.map(lambda x: jax.ShapeDtypeStruct((n, *x.shape[1:]), x.dtype), state.params)
    specs = [to_dict(x) for x in stored_shapes(rows, config.storage)]
    params = _checked("parameters", file.get("splats", {}), specs[0])
    groups = [dict(file.get(key, {})) for key in ("opt_exp_avg", "opt_exp_avg_sq")]
    if all("shN" in group for group in groups):
        converted = _moments_as(
            [group["shN"] for group in groups], [spec["shN"] for spec in specs[1:]], sh_degree
        )
        for group, x in zip(groups, converted, strict=True):
            group["shN"] = x
    moments = []
    for saved, expected in zip(groups, specs[1:], strict=True):
        # Parameters that were not trained have no moments, and those of an empty array hold nothing
        # that could be incompatible.
        saved = {
            name: saved[name] if name in saved and x.size > 0 else np.zeros(x.shape, x.dtype)
            for name, x in expected.items()
        }
        moments.append(_checked("optimizer moments", saved, expected))

    step = file["step"] + 1
    device = array_device(state.params.means)
    capacity = first_capacity(config, n, step, device)
    strategy_arrays = file.get("strategy_arrays", {})
    stats = empty_stats(config, step, capacity, device, int(scalars.get("_budget_init_n", n)))
    for name in _used_stats(config, step):
        x = strategy_arrays.get(name)
        if x is None:
            continue
        _check_arrays("statistics", {name: x}, {name: jax.ShapeDtypeStruct((n,), jnp.float32)})
        stats = stats.replace(**{name: jax.device_put(resized(x, capacity), device)})
    key = state.key
    if "_rng_key" in strategy_arrays:
        key = jax.random.wrap_key_data(jnp.asarray(strategy_arrays["_rng_key"]))

    aux: dict[str, Any] = file.get("aux", {})
    extras: dict[str, Any] = {}
    # Older versions kept arrays with one row per Gaussian in the last two entries.
    for name in ("extras", "scene", "signal"):
        extras.update(aux.pop(name, {}).get("params", {}))
    size, demand = metadata.get("pair_buffer", (0, 0))
    return place_state(
        state.replace(
            step=step,
            num_gaussians=n,
            params=params,
            exp_avg=moments[0],
            exp_avg_sq=moments[1],
            pending=PendingUpdates(),
            stats=stats,
            key=key,
            aux=_restored_aux(state, aux),
            extras=extras,
            shn_threshold=float(metadata.get("shn_v_thr", -1.0)),
            sorted_at=int(metadata.get("sorted_at", -1)),
            planned_capacity=0,
            pairs=PairBuffer(empty_record(device), size, demand),
            scene_scale=float(
                metadata.get("scene_scale", scalars.get("scene_scale", state.scene_scale))
            ),
        ),
        device,
    )


def _checked(
    what: str, saved: dict[str, np.ndarray], expected: dict[str, jax.ShapeDtypeStruct]
) -> Gaussians:
    """The arrays of a checkpoint in the types of ``expected``, if they have its shapes."""
    types = {name: x.dtype for name, x in expected.items()}
    saved = {name: x.astype(types.get(name, x.dtype)) for name, x in saved.items()}
    _check_arrays(what, saved, expected)
    return from_dict(saved)


def _moments_as(
    moments: list[np.ndarray], specs: list[jax.ShapeDtypeStruct], sh_degree: int
) -> list[np.ndarray]:
    """Both moments of ``shN`` as another ``TrainConfig.storage`` keeps them."""
    packed = np.dtype("uint16")
    if moments[1].dtype == specs[1].dtype == packed:
        return moments
    if moments[1].dtype == packed:
        moments = [np.asarray(x) for x in unpack_moments(jnp.asarray(moments[1]))]
    if specs[1].dtype != packed:
        shapes = [x.shape for x in specs]
        return [_with_rows_as(x, y, sh_degree) for x, y in zip(moments, shapes, strict=True)]
    m, v = (jnp.asarray(_with_rows_as(x, specs[1].shape, sh_degree), jnp.float32) for x in moments)
    return [np.zeros(specs[0].shape), np.asarray(pack_moments(m, v, jnp.int32(0)))]


def _with_rows_as(x: np.ndarray, shape: tuple[int, ...], sh_degree: int) -> np.ndarray:
    """One of the moments with another shape.

    The coefficients above ``sh_degree`` had no gradients so far.
    """
    if x.shape == shape:
        return x
    if x.size == 0 or math.prod(shape) == 0:  # first moments of "rmsprop_row"
        return np.zeros(shape, dtype=np.float32)
    if shape[1:] == (1, 1):
        x = x[:, : max((sh_degree + 1) ** 2 - 1, 1)].astype(np.float32)
        return x.mean(axis=(1, 2), keepdims=True)
    return np.broadcast_to(x, shape) if x.shape[1:] == (1, 1) else x


def _strategy_name(state: TrainState) -> str:
    names = {DefaultStrategy: "default", FastStrategy: "fast", MCMCStrategy: "mcmc"}
    return names[type(state.config.strategy)]


def _used_stats(config: TrainConfig, step: int) -> tuple[str, ...]:
    """Fields of ``TrainState.stats`` that step ``step`` uses."""
    if not uses_stats(config, step):
        return ()
    return ("grad2d", "count", "radii") if uses_radii(config, step) else ("grad2d", "count")


def _to_json(x: Any) -> Any:
    """A value of the settings that is no Python number, such as a NumPy one."""
    return x.item() if isinstance(x, np.generic) else str(x)


def _aux_entries(state: TrainState) -> dict[str, tuple[dict[str, Any], Any]]:
    """Named parameters and optimizer state of each kind of correction of the training images."""
    aux = state.aux
    entries: dict[str, tuple[dict[str, Any], Any]] = {}
    if aux.pose_embeds is not None:
        entries["pose_opt"] = ({"embeds": aux.pose_embeds}, aux.pose_opt_state)
    if state.config.post_processing == "bilateral_grid":
        entries["bilateral_grid"] = ({"grids": aux.post_params}, aux.post_opt_state)
    elif state.config.post_processing == "ppisp":
        entries["ppisp"] = (aux.post_params, aux.post_opt_state)
    return entries


def _restored_aux(state: TrainState, saved: Mapping[str, Any]) -> AuxState:
    """Corrections of the training images with the values ``saved``."""
    expected = _aux_entries(state)
    if saved.keys() != expected.keys():
        raise ValueError(
            f"The checkpoint holds the corrections {sorted(saved)}, and the settings ask for "
            f"{sorted(expected)}"
        )
    aux = state.aux
    for name, (params, opt_state) in expected.items():
        arrays, leaves = saved[name].get("params", {}), saved[name].get("opt_leaves", {})
        _check_arrays(f"parameters of {name!r}", arrays, params)
        _check_arrays(f"optimizer state of {name!r}", leaves, _leaves(opt_state))
        treedef = jax.tree.structure(opt_state)
        opt_state = treedef.unflatten([leaves[f"leaf_{i}"] for i in range(treedef.num_leaves)])
        if name == "pose_opt":
            aux = aux._replace(pose_embeds=arrays["embeds"], pose_opt_state=opt_state)
        else:
            post_params = arrays["grids"] if name == "bilateral_grid" else arrays
            aux = aux._replace(post_params=post_params, post_opt_state=opt_state)
    return aux


def _leaves(opt_state: Any) -> dict[str, np.ndarray]:
    """Arrays of an Optax state by their position."""
    return {f"leaf_{i}": np.asarray(x) for i, x in enumerate(jax.tree.leaves(opt_state))}


def _check_arrays(what: str, saved: Mapping[str, Any], expected: Mapping[str, Any]) -> None:
    def describe(arrays: Mapping[str, Any]) -> dict[str, str]:
        return {name: f"{x.dtype}{list(x.shape)}" for name, x in arrays.items()}

    if describe(saved) != describe(expected):
        raise ValueError(
            f"The {what} of the checkpoint are {describe(saved)}, and the settings need "
            f"{describe(expected)}"
        )


def _read(directory: Path) -> dict[str, Any]:
    """Arrays, as NumPy arrays, and other values of a checkpoint."""
    metadata_path, arrays_path = directory / "metadata.json", directory / "arrays"
    if not metadata_path.exists() or not arrays_path.exists():
        raise FileNotFoundError(
            f"No checkpoint at {directory}: metadata.json or arrays/ is missing"
        )
    file = json.loads(metadata_path.read_text(encoding="utf-8"))
    tree: dict[str, Any] = {}
    if file.get("has_orbax_arrays", True):
        with ocp.PyTreeCheckpointer() as checkpointer:
            arrays = checkpointer.metadata(arrays_path).item_metadata.tree
            as_numpy = jax.tree.map(lambda _: ocp.RestoreArgs(restore_type=np.ndarray), arrays)
            tree = checkpointer.restore(arrays_path, restore_args=as_numpy)
    _restore_empty_arrays(tree, file.get("empty_arrays", {}))
    return {
        **tree,
        "step": int(file.get("step", 0)),
        "num_gaussians": int(file.get("num_gaussians", 0)),
        "strategy_scalars": file.get("strategy_scalars", {}),
        "metadata": file.get("metadata", {}),
    }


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
            arr = np.asarray(v)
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
        cur[parts[-1]] = np.zeros(tuple(spec["shape"]), dtype=jnp.dtype(spec["dtype"]))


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
            if isinstance(payload, dict) and payload.get("format") == _FORMAT:
                return
    raise FileExistsError(f"Refusing to replace a non-checkpoint directory: {path}")
