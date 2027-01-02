# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Immutable JAX pytree dataclasses without requiring Flax."""

from __future__ import annotations

import dataclasses
import sys
from collections.abc import Mapping
from typing import Any, TypeVar, cast, dataclass_transform

import jax

TNode = TypeVar("TNode", bound="PyTreeNode")

#: Registry of ``(cls, data_field_names)`` for optional ``flax.serialization`` interop.
_REGISTERED_NODES: list[tuple[type, tuple[str, ...]]] = []
_FLAX_REGISTERED: set[type] = set()


def field(
    pytree_node: bool = True,
    *,
    metadata: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> Any:
    """Declare a :class:`PyTreeNode` field, marking static metadata with ``pytree_node=False``."""
    meta = dict(metadata) if metadata is not None else {}
    meta["pytree_node"] = pytree_node
    return dataclasses.field(metadata=meta, **kwargs)


def _register_with_flax_serialization(cls: type, data_fields: tuple[str, ...]) -> None:
    if cls in _FLAX_REGISTERED:
        return
    ser = sys.modules.get("flax.serialization")
    if ser is None:
        return

    def to_state_dict(x: Any) -> dict[str, Any]:
        return {name: ser.to_state_dict(getattr(x, name)) for name in data_fields}

    def from_state_dict(x: Any, state: dict[str, Any]) -> Any:
        remaining = state.copy()
        updates = {}
        for name in data_fields:
            if name not in remaining:
                raise ValueError(
                    f"Missing field {name} in state dict while restoring an instance of "
                    f"{cls.__name__}, at path {ser.current_path()}"
                )
            updates[name] = ser.from_state_dict(getattr(x, name), remaining.pop(name), name=name)
        if remaining:
            names = ",".join(remaining.keys())
            raise ValueError(
                f'Unknown field(s) "{names}" in state dict while restoring an instance of '
                f"{cls.__name__} at path {ser.current_path()}"
            )
        return x.replace(**updates)

    ser.register_serialization_state(cls, to_state_dict, from_state_dict, override=True)
    _FLAX_REGISTERED.add(cls)


def register_flax_serialization() -> None:
    """Register all :class:`PyTreeNode` subclasses with ``flax.serialization`` if imported."""
    if "flax.serialization" not in sys.modules:
        try:
            import flax.serialization  # noqa: F401
        except ImportError:
            return
    for cls, data_fields in _REGISTERED_NODES:
        _register_with_flax_serialization(cls, data_fields)


@dataclass_transform(frozen_default=True, field_specifiers=(field,))
class PyTreeNode:
    """Base class for immutable dataclasses registered as JAX pytrees.

    Subclasses are automatically transformed into frozen dataclasses and registered via
    :func:`jax.tree_util.register_dataclass`. Fields default to pytree children; pass
    ``field(pytree_node=False)`` for static metadata fields.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__()
        kwargs.setdefault("frozen", True)
        data_cls: Any = dataclasses.dataclass(**kwargs)(cls)
        data_fields: list[str] = []
        meta_fields: list[str] = []
        for f in dataclasses.fields(data_cls):
            if f.metadata.get("pytree_node", True):
                data_fields.append(f.name)
            else:
                meta_fields.append(f.name)
        jax.tree_util.register_dataclass(data_cls, data_fields, meta_fields)
        entry = (data_cls, tuple(data_fields))
        _REGISTERED_NODES.append(entry)
        _register_with_flax_serialization(*entry)

    def replace(self: TNode, **overrides: Any) -> TNode:
        """Return a new instance with the specified fields replaced."""
        return cast(TNode, dataclasses.replace(cast(Any, self), **overrides))
