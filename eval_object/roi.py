from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple

@dataclass(frozen=True)
class RoiBox:
    id: str
    start_zyx: Tuple[int, int, int]
    end_zyx: Tuple[int, int, int]

    @property
    def slicer(self) -> Tuple[slice, slice, slice]:
        z0, y0, x0 = self.start_zyx
        z1, y1, x1 = self.end_zyx
        return slice(z0, z1), slice(y0, y1), slice(x0, x1)

    @property
    def shape(self) -> Tuple[int, int, int]:
        return tuple(int(e - s) for s, e in zip(self.start_zyx, self.end_zyx))
