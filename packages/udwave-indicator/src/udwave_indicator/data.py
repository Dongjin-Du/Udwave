"""Immutable matrix inputs and their measurement provenance."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]
Group = tuple[int, int, float]


def freeze(x: ArrayLike, name: str = "values") -> Array:
    a = np.asarray(x)
    if a.dtype.kind not in "iuf" or not a.size or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a nonempty finite real array")
    return np.frombuffer(np.asarray(a, dtype=float).tobytes(), dtype=float).reshape(a.shape)


def real(x, name: str) -> float:
    if (
        isinstance(x, (bool, np.bool_))
        or not isinstance(x, (int, float, np.integer, np.floating))
        or not np.isfinite(x)
    ):
        raise ValueError(f"{name} must be finite and real")
    return float(x)


def label(s, name: str) -> str:
    if not isinstance(s, str) or not s.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return s


def index(x) -> int:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) or x < 0:
        raise ValueError("Expected a nonnegative integer index")
    return int(x)


def group(key) -> Group:
    tx, rx, f = key
    f = real(f, "frequency_hz")
    if f <= 0:
        raise ValueError("frequency_hz must be positive")
    return index(tx), index(rx), f


class Origin(NamedTuple):
    tx: int
    rx: int
    frequency_hz: float
    pulse: int
    start: int | None
    stop: int | None
    start_s: float


@dataclass(frozen=True, eq=False)
class DIInput:
    """One observation in an ordered measurement. Rows are channels, columns are samples."""

    sample_id: str
    test_id: str
    values: ArrayLike
    dt_s: float
    item_id: str = "0"
    protocol: str = "default"
    unit: str = "V"
    groups: tuple[Group, ...] = ()
    sources: tuple[Origin, ...] = ()
    processing: str = "direct"
    domain: str = "time"

    def __post_init__(self):
        for attr in ("sample_id", "test_id", "item_id", "protocol", "unit", "processing"):
            label(getattr(self, attr), attr)
        if self.domain not in ("time", "spectrum", "features"):
            raise ValueError("Unknown DIInput domain")
        a = freeze(self.values)
        if a.ndim == 1:
            a = a[None, :]
        if a.ndim != 2:
            raise ValueError("values must have shape (samples,) or (channels, samples)")
        dt = real(self.dt_s, "dt_s")
        if dt <= 0:
            raise ValueError("dt_s must be positive")
        keys = tuple(group(g) for g in self.groups)
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate channel groups")
        sources = tuple(self.sources)
        if any(not isinstance(s, Origin) for s in sources):
            raise TypeError("sources must contain Origin objects")
        object.__setattr__(self, "values", a)
        object.__setattr__(self, "dt_s", dt)
        object.__setattr__(self, "groups", keys)
        object.__setattr__(self, "sources", sources)

    @property
    def key(self) -> tuple[str, str, str]:
        return self.sample_id, self.test_id, self.item_id

    def compatible(self, other: DIInput) -> None:
        for field in ("protocol", "unit", "groups", "processing", "domain"):
            if getattr(self, field) != getattr(other, field):
                raise ValueError(f"Incompatible {field} for {self.key} and {other.key}")
        if self.values.shape != other.values.shape or not np.isclose(
            self.dt_s, other.dt_s, rtol=1e-6, atol=0
        ):
            raise ValueError("Inputs need the same shape and sample interval")


def from_arrays(
    sample_id: str,
    values: ArrayLike,
    *,
    dt_s: float,
    test_ids: Sequence[str] | None = None,
    **kwargs,
) -> tuple[DIInput, ...]:
    """Create one item per test from (tests, time) or (tests, channels, time)."""
    a = np.asarray(values)
    if a.ndim not in (2, 3) or not len(a):
        raise ValueError("Expected (tests, time) or (tests, channels, time)")
    names = tuple(str(i) for i in range(len(a))) if test_ids is None else tuple(test_ids)
    if len(set(names)) != len(a) or len(names) != len(a):
        raise ValueError("Provide one unique test ID per measurement")
    return tuple(DIInput(sample_id, n, row, dt_s, **kwargs) for n, row in zip(names, a))


class Rejection(NamedTuple):
    sample_id: str
    test_id: str
    group: Group
    pulse: int
    status: str


@dataclass(frozen=True)
class Prepared(Sequence[DIInput]):
    items: tuple[DIInput, ...]
    rejected: tuple[Rejection, ...] = ()

    def __len__(self):
        return len(self.items)

    def __getitem__(self, key):
        return self.items[key]


def validate(items: Iterable[DIInput]) -> tuple[DIInput, ...]:
    rows = tuple(items)
    if not rows or not all(isinstance(r, DIInput) for r in rows):
        raise ValueError("Expected at least one DIInput")
    if len({r.key for r in rows}) != len(rows):
        raise ValueError("Each (sample_id, test_id, item_id) must be unique")
    for row in rows[1:]:
        rows[0].compatible(row)
    return rows
