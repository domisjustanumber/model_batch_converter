"""Access packaged sidecar specification files."""

from __future__ import annotations

from importlib.resources import files
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from importlib.resources.abc import Traversable

_SPEC_DIR = "specs"
_SIDECAR_SPEC_NAME = "sidecar-spec.md"


def sidecar_spec_path() -> Traversable:
    """Return the packaged sidecar specification file."""
    return files("model_batch_converter").joinpath(_SPEC_DIR, _SIDECAR_SPEC_NAME)


def read_sidecar_spec() -> str:
    """Read the packaged sidecar specification as UTF-8 text."""
    return sidecar_spec_path().read_text(encoding="utf-8")
