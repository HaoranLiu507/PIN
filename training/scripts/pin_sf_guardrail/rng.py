"""RNG snapshot / restore for preflight (training order must be unchanged).

Covers ``random``, NumPy, Torch CPU/CUDA. Dataloader iterator / sampler
epoch state is **not** fully serializable in general — callers must also
rebuild iterators from a known sampler epoch after restore (documented below).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import torch


@dataclass
class RngSnapshot:
    """Serializable RNG state plus notes for dataloader recovery."""

    python_state: Any
    numpy_state: Dict[str, Any]
    torch_cpu_state: torch.Tensor
    torch_cuda_states: Optional[List[torch.Tensor]] = None
    notes: Dict[str, Any] = field(default_factory=dict)


def snapshot_rng(
    *,
    dataloader_notes: Optional[Dict[str, Any]] = None,
) -> RngSnapshot:
    """Capture Python / NumPy / Torch CPU / all CUDA RNG states.

    Dataloader notes (recommended keys):
      - ``sampler_epoch``: last ``DistributedSampler.set_epoch`` value
      - ``global_step`` / ``batch_index``: how far iterators advanced
      - ``rebuild_iterators``: True → caller must ``_cycle(loader)`` again
        after restore (iterator position is not restored by this API)
    """
    cuda_states = None
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        cuda_states = [torch.cuda.get_rng_state(i) for i in range(torch.cuda.device_count())]
    notes = {
        "dataloader_iterator_state": (
            "Not captured. After restore_rng, rebuild cyclic iterators "
            "(_cycle) and re-apply DistributedSampler.set_epoch if used."
        ),
        "amp_gradscaler_state": (
            "Not captured here; save/restore GradScaler.state_dict separately "
            "if preflight runs under AMP."
        ),
    }
    if dataloader_notes:
        notes.update(dict(dataloader_notes))
    return RngSnapshot(
        python_state=random.getstate(),
        numpy_state=np.random.get_state(),
        torch_cpu_state=torch.get_rng_state(),
        torch_cuda_states=cuda_states,
        notes=notes,
    )


def restore_rng(snap: RngSnapshot) -> Dict[str, Any]:
    """Restore RNG states. Returns ``snap.notes`` for dataloader rebuild."""
    random.setstate(snap.python_state)
    np.random.set_state(snap.numpy_state)
    torch.set_rng_state(snap.torch_cpu_state)
    if snap.torch_cuda_states is not None and torch.cuda.is_available():
        n = min(len(snap.torch_cuda_states), torch.cuda.device_count())
        for i in range(n):
            torch.cuda.set_rng_state(snap.torch_cuda_states[i], i)
    return dict(snap.notes)


__all__ = ["RngSnapshot", "restore_rng", "snapshot_rng"]
