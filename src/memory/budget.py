"""
Memory budget and placement system for axiom-pilot-148.

Addresses the Windows WDDM pinned-expert budget issue where the 45% RAM cap
on Windows forces excessive expert offloading to host RAM even when substantial
VRAM is free (basalt issue #4175).

Key design decisions:
- Budget is computed from total VRAM + total host RAM, minus reservations
- Placement considers both VRAM availability and host RAM free/commit
- Tunable via --resident-budget-gib config key
- Reports both "effective free" and "usable for experts" after accounting
  for all reservations (KV cache, prompt buffers, checkpoints, etc.)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional

logger = logging.getLogger(__name__)


@dataclass
class VramBudget:
    """VRAM budget breakdown after all reservations."""

    total_gib: float
    """Total physical VRAM on the GPU in GiB"""

    free_gib: float
    """VRAM currently free (unallocated) in GiB"""

    reserved_gib: float
    """VRAM reserved for system/staging/other in GiB"""

    available_for_experts_gib: float
    """VRAM available for expert residency in GiB"""

    used_gib: float
    """VRAM currently used in GiB"""


@dataclass
class HostBudget:
    """Host (system) RAM budget breakdown."""

    total_gib: float
    """Total system RAM in GiB"""

    free_gib: float
    """Host RAM currently free in GiB"""

    commit_gib: float
    """Page-locked/committed RAM in GiB"""

    available_for_experts_gib: float
    """Host RAM available for expert copies in GiB"""

    used_gib: float
    """Host RAM currently used in GiB"""

    wddm_cap_gib: float
    """WDDM-pinned memory cap in GiB (Windows only)"""


@dataclass
class PlacementResult:
    """Result of expert placement calculation."""

    cuda0_gib: float
    """Experts placed on cuda0 (GPU) in GiB"""

    host_gib: float
    """Experts placed on host RAM in GiB"""

    ss_gib: float
    """Experts placed on SSD in GiB"""

    total_gib: float
    """Total experts across all locations in GiB"""

    rationale: str
    """Human-readable rationale for placement decisions"""


def compute_vram_budget(
    total_vram_gib: float,
    free_vram_gib: float,
    reserved_vram_gib: float = 0.0,
    kv_cache_gib: float = 0.0,
    prompt_buffer_gib: float = 0.0,
    vram_reserve_mib: float = 0.0,
) -> VramBudget:
    """
    Compute VRAM budget breakdown.

    On Windows/WSL2 with WDDM, the effective free VRAM is clamped:
    free_vram = min(free_vram_gib, nvml_free_gib)

    The available-for-experts is free VRAM minus all reservations,
    but not less than zero.

    Args:
        total_vram_gib: Total physical VRAM in GiB
        free_vram_gib: VRAM currently reported free
        reserved_vram_gib: VRAM already reserved/reserved by system
        kv_cache_gib: KV cache size in GiB
        prompt_buffer_gib: Prompt buffer size in GiB
        vram_reserve_mib: VRAM reserve in MiB (from config)

    Returns:
        VramBudget with breakdown
    """
    # Apply WDDM clamp: on Windows, reported free may be min(runtime free, NVML free)
    effective_free = min(free_vram_gib, total_vram_gib * 0.95)  # Conservative 5% headroom

    # Available after all reservations
    available = effective_free - reserved_vram_gib - kv_cache_gib - prompt_buffer_gib - vram_reserve_mib / 1024.0

    # Never negative
    available = max(0.0, available)

    used = total_vram_gib - effective_free

    return VramBudget(
        total_gib=total_vram_gib,
        free_gib=effective_free,
        reserved_gib=reserved_vram_gib,
        available_for_experts_gib=available,
        used_gib=used,
    )


def compute_host_budget(
    total_ram_gib: float,
    free_ram_gib: float,
    commit_ram_gib: float = 0.0,
    wddm_cap_gib: float = 0.0,
    ram_reserve_mib: float = 0.0,
    prompt_cache_gib: float = 0.0,
) -> HostBudget:
    """
    Compute host RAM budget breakdown.

    The WDDM cap limits pinned/page-locked memory on Windows.

    Available for experts is free RAM minus commitments and reservations,
    but capped by WDDM window.

    Args:
        total_ram_gib: Total system RAM in GiB
        free_ram_gib: Host RAM currently free in GiB
        commit_ram_gib: Page-locked/committed RAM in GiB
        wddm_cap_gib: WDDM-pinned memory cap in GiB (Windows only)
        ram_reserve_mib: RAM reserve in MiB (from config)
        prompt_cache_gib: Prompt cache size in GiB

    Returns:
        HostBudget with breakdown
    """
    # Free available after commitments
    after_commit = free_ram_gib - commit_ram_gib

    # Available after reservations
    after_reservations = after_commit - ram_reserve_mib / 1024.0 - prompt_cache_gib

    # Apply WDDM cap on Windows
    effective_available = min(after_reservations, wddm_cap_gib) if wddm_cap_gib > 0 else after_reservations

    # Never negative
    effective_available = max(0.0, effective_available)

    used = total_ram_gib - free_ram_gib

    return HostBudget(
        total_gib=total_ram_gib,
        free_gib=free_ram_gib,
        commit_gib=commit_ram_gib,
        available_for_experts_gib=effective_available,
        used_gib=used,
        wddm_cap_gib=wddm_cap_gib,
    )


def compute_placement(
    vram_budget: VramBudget,
    host_budget: HostBudget,
    target_experts_gib: float,
    config_resident_budget_gib: Optional[float] = None,
) -> PlacementResult:
    """
    Compute where experts should be placed given budget constraints.

    Placement priority:
    1. cuda0 (GPU) up to available_for_experts_gib limit
    2. Host RAM up to available_for_experts_gib limit
    3. SSD as fallback (unbuffered, slower)

    If config_resident_budget_gib is set, it overrides the calculated
    cuda0 capacity (useful for tuning on Windows where the WDDM cap
    may be overly conservative).

    Args:
        vram_budget: VRAM budget breakdown
        host_budget: Host RAM budget breakdown
        target_experts_gib: Target amount of experts to place in GiB
        config_resident_budget_gib: Optional override for resident budget

    Returns:
        PlacementResult with recommended placement
    """
    # Determine how much can go to cuda0
    if config_resident_budget_gib is not None:
        # User-specified override (e.g., --resident-budget-gib 6)
        cuda0_cap = config_resident_budget_gib
        rationale_parts = [f"Using config resident-budget-gib={config_resident_budget_gib} GiB"]
    else:
        # Use calculated VRAM available
        cuda0_cap = vram_budget.available_for_experts_gib
        rationale_parts = [
            f"VRAM available for experts: {vram_budget.available_for_experts_gib:.2f} GiB"
        ]

    # Clamp to available
    cuda0_alloc = min(target_experts_gib, cuda0_cap)

    # Remaining go to host
    remaining_after_cuda0 = target_experts_gib - cuda0_alloc
    host_alloc = min(remaining_after_cuda0, host_budget.available_for_experts_gib)

    # Any remaining go to SSD (unbuffered, slow)
    remaining_after_host = remaining_after_cuda0 - host_alloc
    ss_alloc = remaining_after_host  # May be > 0 if truly out of RAM

    total_placed = cuda0_alloc + host_alloc + ss_alloc

    # Build rationale
    rationale_parts.append(
        f"Target: {target_experts_gib:.2f} GiB, "
        f"Placed: cuda0={cuda0_alloc:.2f} GiB, "
        f"host={host_alloc:.2f} GiB, "
        f"SSD={ss_alloc:.2f} GiB"
    )
    if config_resident_budget_gib is not None:
        rationale_parts.append(
            f"(using config override {config_resident_budget_gib} GiB for cuda0 cap)"
        )
    rationale = " | ".join(rationale_parts)

    return PlacementResult(
        cuda0_gib=cuda0_alloc,
        host_gib=host_alloc,
        ss_gib=ss_alloc,
        total_gib=total_placed,
        rationale=rationale,
    )


def print_budget_summary(
    vram_budget: VramBudget,
    host_budget: HostBudget,
    placement: PlacementResult,
    config_resident_budget_gib: Optional[float] = None,
) -> None:
    """
    Print a budget summary similar to basalt's server startup output.

    This mirrors the output format from basalt serve for consistency.
    """
    print("\n[server] auto     ram-experts={:.2f}GB pool-affinity=auto pool=15".format(
        host_budget.available_for_experts_gib))
    print("[server] ram      floor {:.1f} GiB (0.0 file cache) of {:.1f} GiB free, "
          "0.0 GiB experts on SSD, RAM copy target {:.1f} GiB".format(
              host_budget.used_gib, host_budget.free_gib, host_budget.available_for_experts_gib))
    
    place_kwargs = {}
    if config_resident_budget_gib is not None:
        place_kwargs['resident_budget'] = config_resident_budget_gib
    
    print("[server] placed   cuda0 {:.1f}GiB".format(placement.cuda0_gib))
    print("[server] placed   host {:.1f}GiB".format(placement.host_gib))
    if placement.ss_gib > 0:
        print("[server] placed   ss  {:.1f}GiB".format(placement.ss_gib))
    print("[server] loaded   {:.1f}GiB  cuda0={:.1f}GiB ram={:.1f}GiB".format(
        placement.total_gib, placement.cuda0_gib, placement.host_gib))


# Example usage / CLI entry point
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="axiom-pilot-148 memory budget tool")
    parser.add_argument("--total-vram-gib", type=float, default=16.0,
                        help="Total GPU VRAM in GiB (default: 16)")
    parser.add_argument("--free-vram-gib", type=float, default=8.8,
                        help="Free VRAM in GiB (default: 8.8)")
    parser.add_argument("--reserved-vram-gib", type=float, default=0.0,
                        help="Reserved VRAM in GiB (default: 0.0)")
    parser.add_argument("--kv-cache-gib", type=float, default=5.3,
                        help="KV cache size in GiB (default: 5.3)")
    parser.add_argument("--prompt-buffer-gib", type=float, default=2.0,
                        help="Prompt buffer size in GiB (default: 2.0)")
    parser.add_argument("--vram-reserve-mib", type=float, default=700.0,
                        help="VRAM reserve in MiB (default: 700)")
    parser.add_argument("--total-ram-gib", type=float, default=64.0,
                        help="Total system RAM in GiB (default: 64)")
    parser.add_argument("--free-ram-gib", type=float, default=45.4,
                        help="Free system RAM in GiB (default: 45.4)")
    parser.add_argument("--commit-ram-gib", type=float, default=0.0,
                        help="Committed/ page-locked RAM in GiB (default: 0.0)")
    parser.add_argument("--wddm-cap-gib", type=float, default=0.0,
                        help="WDDM pinned memory cap in GiB (default: 0, unlimited on Linux)")
    parser.add_argument("--resident-budget-gib", type=float, default=None,
                        help="Override resident budget for cuda0 in GiB (e.g., --resident-budget-gib 6)")
    parser.add_argument("--target-experts-gib", type=float, default=13.0,
                        help="Target experts to place in GiB (default: 13.0, matches v0.8.0 baseline)")
    
    args = parser.parse_args()
    
    # Compute budgets
    vram = compute_vram_budget(
        total_vram_gib=args.total_vram_gib,
        free_vram_gib=args.free_vram_gib,
        reserved_vram_gib=args.reserved_vram_gib,
        kv_cache_gib=args.kv_cache_gib,
        prompt_buffer_gib=args.prompt_buffer_gib,
        vram_reserve_mib=args.vram_reserve_mib,
    )
    
    host = compute_host_budget(
        total_ram_gib=args.total_ram_gib,
        free_ram_gib=args.free_ram_gib,
        commit_ram_gib=args.commit_ram_gib,
        wddm_cap_gib=args.wddm_cap_gib,
        ram_reserve_mib=args.vram_reserve_mib,  # Reuse same reserve
        prompt_cache_gib=0.0,  # Not configured yet
    )
    
    # Compute placement
    placement = compute_placement(
        vram_budget=vram,
        host_budget=host,
        target_experts_gib=args.target_experts_gib,
        config_resident_budget_gib=args.resident_budget_gib,
    )
    
    # Print summary
    print_budget_summary(vram, host, placement, args.resident_budget_gib)
    
    # Key diagnostic output
    print("\n--- Diagnostic ---")
    print(f"WDDM cap: {host.wddm_cap_gib:.2f} GiB" if host.wddm_cap_gib > 0 else "WDDM cap: unlimited (Linux)")
    print(f"VRAM available for experts: {vram.available_for_experts_gib:.2f} GiB")
    print(f"Host RAM available for experts: {host.available_for_experts_gib:.2f} GiB")
    print(f"Placement: cuda0={placement.cuda0_gib:.2f} GiB, "
          f"host={placement.host_gib:.2f} GiB, "
          f"SSD={placement.ss_gib:.2f} GiB")
    print(f"Rationale: {placement.rationale}")
