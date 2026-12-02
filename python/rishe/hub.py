"""Model download and cache.

Downloads are explicit; importing or using Rishe never touches the network.
The cache lives in ``$RISHE_HOME/models`` or ``~/.cache/rishe/models``.

    >>> from rishe import hub
    >>> path = hub.pull("hazm-fasttext-300")
    >>> hub.cached("hazm-fasttext-300") == path
    True

Every function runs the Rust hub in ``src/hub.rs``, the same code as the
``rishe hub`` command, so the two cannot disagree about the cache.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, NamedTuple, Optional

from . import _core

__all__ = [
    "MODELS",
    "PACKS",
    "cache_dir",
    "cached",
    "info",
    "is_pack",
    "path",
    "pull",
    "remove",
    "unlock",
    "verify",
]


class Model(NamedTuple):
    url: str
    sha256: str
    filename: str
    size: int


_models, _packs, _standalone, _required = _core._hub_registry()

MODELS: Dict[str, Model] = {name: Model(*rest) for name, *rest in _models}

# Task packs share one manifest; standalone packs carry their own.
PACKS: Dict[str, str] = dict(_packs)

_ALL_PACKS: Dict[str, str] = {**PACKS, **dict(_standalone)}

PACK_REQUIRED = tuple(_required)


def _known(name: str) -> str:
    if name not in MODELS and name not in _ALL_PACKS:
        raise ValueError(
            f"unknown model or pack {name!r}; "
            f"models: {', '.join(MODELS)}; packs: {', '.join(_ALL_PACKS)}"
        )
    return name


def cache_dir() -> Path:
    """Directory where downloaded models live."""
    return Path(_core._hub_cache_dir())


def is_pack(name: str) -> bool:
    """Whether ``name`` refers to a task pack rather than a single model file."""
    return name in _ALL_PACKS


def cached(name: str) -> Optional[Path]:
    """Return the cached path of a model or pack, or ``None`` when missing.

    Models resolve to a file, task packs to a directory.
    """
    found = _core._hub_cached(_known(name))
    return None if found is None else Path(found)


def path(name: str) -> Path:
    """Return the cached path of a model or pack, raising when it was not pulled."""
    target = cached(name)
    if target is None:
        raise FileNotFoundError(
            f"{name!r} is not cached; run: rishe hub pull {name} "
            f"(or rishe.hub.pull({name!r}))"
        )
    return target


def pull(
    name_or_url: str,
    *,
    sha256: Optional[str] = None,
    filename: Optional[str] = None,
    force: bool = False,
) -> Path:
    """Download a known model or task pack (or a custom URL) and return its path.

    Custom URLs must pass ``sha256``; the checksum is verified before the file
    is moved into place, so an interrupted or tampered download is never used.
    An already cached file is hashed again on every pull; use ``cached`` when
    you only need the path.

    Raises ValueError for a request that cannot succeed and RuntimeError when
    the download fails.
    """
    return Path(_core._hub_pull(name_or_url, sha256, filename, force))


def info(name: str) -> Optional[dict]:
    """Return cache information for a model or pack, or ``None`` when missing.

    The returned dict always carries the same five keys, including ``partial``,
    so a caller can test it without ``.get`` or a ``KeyError``.
    """
    entry = _core._hub_info(_known(name))
    if entry is None:
        return None
    kind, target, size, partial = entry
    return {"name": name, "kind": kind, "path": str(target), "bytes": size, "partial": partial}


def remove(name: str) -> bool:
    """Remove a cached model or pack. Returns whether anything was removed."""
    return _core._hub_remove(_known(name))


def unlock(name: str) -> bool:
    """Clear a download lock left behind by a killed process.

    A lock that is still being refreshed belongs to a running download and is
    refused with RuntimeError.
    """
    return _core._hub_unlock(_known(name))


def verify(name: str) -> bool:
    """Verify cached files against their known checksums."""
    return _core._hub_verify(_known(name))
