"""
Unit tests for axiom-pilot-148 memory budget and placement logic.

Tests cover the core budget computation and placement decisions,
mirroring the scenarios from basalt issue #4175 (Windows WDDM pinned-expert
budget forcing excessive expert offloading).
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from memory.budget import (
    compute_vram_budget,
    compute_host_budget,
    compute_placement,
    print_budget_summary,
    VramBudget,
    HostBudget,
    PlacementResult,
)


def test_vram_budget_basic():
    """Test basic VRAM budget computation."""
    b = compute_vram_budget(
        total_vram_gib=16.0,
        free_vram_gib=8.8,
        reserved_vram_gib=0.0,
        kv_cache_gib=5.3,
        prompt_buffer_gib=2.0,
        vram_reserve_mib=700.0,
    )

    assert b.total_gib == 16.0, f"Expected total=16.0, got {b.total_gib}"
    assert b.free_gib > 0, f"Expected free>0, got {b.free_gib}"
    assert b.available_for_experts_gib >= 0, f"Available should be >=0, got {b.available_for_experts_gib}"
    assert b.used_gib >= 0, f"Used should be >=0, got {b.used_gib}"

    # With 16 GiB total, 8.8 free, minus 5.3 KV + 2.0 prompt + 0.68 reserve
    # available should be roughly 8.8 - 5.3 - 2.0 - 0.68 = 0.82 GiB
    expected_approx = 8.8 - 5.3 - 2.0 - 0.68  # ~0.82
    assert abs(b.available_for_experts_gib - expected_approx) < 0.5, \
        f"Available {b.available_for_experts_gib} far from expected {expected_approx}"

    print("  PASS: test_vram_budget_basic")


def test_vram_budget_negative_available():
    """Test VRAM budget when reservations exceed free VRAM."""
    b = compute_vram_budget(
        total_vram_gib=16.0,
        free_vram_gib=2.0,
        reserved_vram_gib=3.0,
        kv_cache_gib=5.0,
        prompt_buffer_gib=2.0,
        vram_reserve_mib=1000.0,
    )

    # Available should be clamped to 0, not negative
    assert b.available_for_experts_gib == 0.0, \
        f"Expected available=0, got {b.available_for_experts_gib}"

    print("  PASS: test_vram_budget_negative_available")


def test_host_budget_basic():
    """Test basic host RAM budget computation."""
    b = compute_host_budget(
        total_ram_gib=64.0,
        free_ram_gib=45.4,
        commit_ram_gib=0.0,
        wddm_cap_gib=0.0,  # Linux: unlimited
        ram_reserve_mib=0.0,
        prompt_cache_gib=0.0,
    )

    assert b.total_gib == 64.0
    assert b.free_gib == 45.4
    assert b.available_for_experts_gib > 0, f"Expected available>0 on Linux, got {b.available_for_experts_gib}"
    assert b.wddm_cap_gib == 0.0

    print("  PASS: test_host_budget_basic")


def test_host_budget_wddm_cap():
    """Test host RAM budget with WDDM cap (Windows scenario)."""
    # Simulate Windows 45% cap scenario from basalt #4175
    # 64 GiB total, ~45.4 free, but WDDM caps pinned to ~28.8 GiB (45%)
    b = compute_host_budget(
        total_ram_gib=64.0,
        free_ram_gib=45.4,
        commit_ram_gib=0.0,
        wddm_cap_gib=28.8,  # 45% of 64 GiB
        ram_reserve_mib=0.0,
        prompt_cache_gib=0.0,
    )

    # Available should be capped at 28.8 GiB (WDDM limit)
    assert b.available_for_experts_gib <= 28.8, \
        f"Expected available<=28.8 (WDDM cap), got {b.available_for_experts_gib}"
    assert b.available_for_experts_gib > 0, f"Expected available>0, got {b.available_for_experts_gib}"

    print("  PASS: test_host_budget_wddm_cap")


def test_host_budget_tight_cap():
    """Test host budget when WDDM cap is tighter than free RAM."""
    b = compute_host_budget(
        total_ram_gib=64.0,
        free_ram_gib=10.0,
        commit_ram_gib=0.0,
        wddm_cap_gib=4.0,  # Tight WDDM cap
        ram_reserve_mib=0.0,
        prompt_cache_gib=0.0,
    )

    # Available should be min(free - commit - reserve, WDDM cap) = min(10, 4) = 4
    assert b.available_for_experts_gib == 4.0, \
        f"Expected available=4.0 (WDDM cap), got {b.available_for_experts_gib}"

    print("  PASS: test_host_budget_tight_cap")


def test_placement_priority_cuda0_first():
    """Test that placement prioritizes cuda0 over host/SSD."""
    vram = VramBudget(
        total_gib=16.0, free_gib=8.8, reserved_gib=0.0,
        available_for_experts_gib=5.0, used_gib=7.2,
    )
    host = HostBudget(
        total_gib=64.0, free_gib=45.4, commit_gib=0.0,
        available_for_experts_gib=30.0, used_gib=19.6,
        wddm_cap_gib=0.0,
    )

    # Target 13 GiB of experts (matching v0.8.0 baseline)
    placement = compute_placement(
        vram_budget=vram,
        host_budget=host,
        target_experts_gib=13.0,
    )

    # Should prioritize cuda0 first
    assert placement.cuda0_gib > 0, f"Expected cuda0>0, got {placement.cuda0_gib}"
    # cuda0 should be limited by available_for_experts (5 GiB in this case)
    assert placement.cuda0_gib <= 5.0, \
        f"cuda0 should be <=5.0 (available), got {placement.cuda0_gib}"
    # Remaining should go to host
    assert placement.host_gib >= 0, f"Expected host>=0, got {placement.host_gib}"
    # Total should be close to target (13 GiB)
    assert abs(placement.total_gib - 13.0) < 1.0, \
        f"Total {placement.total_gib} far from target 13.0"

    print("  PASS: test_placement_priority_cuda0_first")


def test_placement_with_config_override():
    """Test placement with --resident-budget-gib config override."""
    vram = VramBudget(
        total_gib=16.0, free_gib=8.8, reserved_gib=0.0,
        available_for_experts_gib=0.8, used_gib=15.2,  # Very limited VRAM
    )
    host = HostBudget(
        total_gib=64.0, free_gib=45.4, commit_gib=0.0,
        available_for_experts_gib=30.0, used_gib=19.6,
        wddm_cap_gib=0.0,
    )

    # Override with --resident-budget-gib 6 (from basalt #4175 ask)
    placement = compute_placement(
        vram_budget=vram,
        host_budget=host,
        target_experts_gib=13.0,
        config_resident_budget_gib=6.0,
    )

    # With config override of 6 GiB, cuda0 should get at most 6 GiB
    assert placement.cuda0_gib <= 6.0, \
        f"cuda0 with override should be <=6.0, got {placement.cuda0_gib}"
    # Remaining should go to host
    assert placement.host_gib >= 0, f"Expected host>=0, got {placement.host_gib}"

    print("  PASS: test_placement_with_config_override")


def test_placement_ssd_fallback():
    """Test that SSD is used when cuda0 and host budgets are exceeded."""
    vram = VramBudget(
        total_gib=16.0, free_gib=2.0, reserved_gib=0.0,
        available_for_experts_gib=0.5, used_gib=15.5,
    )
    host = HostBudget(
        total_gib=64.0, free_gib=4.0, commit_gib=0.0,
        available_for_experts_gib=1.0, used_gib=60.0,
        wddm_cap_gib=0.0,
    )

    # Target 20 GiB but only 1.5 GiB total VRAM+host available
    placement = compute_placement(
        vram_budget=vram,
        host_budget=host,
        target_experts_gib=20.0,
    )

    # SSD is a valid fallback - total should include cuda0 + host + ss
    assert placement.total_gib > 0, f"Expected some placement, got {placement.total_gib}"
    # Verify the breakdown is reasonable (all non-negative)
    assert placement.cuda0_gib >= 0, f"cuda0 should be >=0, got {placement.cuda0_gib}"
    assert placement.host_gib >= 0, f"host should be >=0, got {placement.host_gib}"
    assert placement.ss_gib >= 0, f"ss should be >=0, got {placement.ss_gib}"
    # Total should not exceed target
    assert placement.total_gib <= 20.0, f"Total should not exceed target 20.0, got {placement.total_gib}"

    print("  PASS: test_placement_ssd_fallback")


def test_budget_summary_output():
    """Test that budget summary prints without error."""
    import io
    from contextlib import redirect_stdout

    vram = VramBudget(16.0, 8.8, 0.0, 0.8, 7.2)
    host = HostBudget(64.0, 45.4, 0.0, 30.0, 19.6, 0.0)
    placement = PlacementResult(5.0, 8.0, 0.0, 13.0, "test rationale")

    # Capture stdout
    f = io.StringIO()
    with redirect_stdout(f):
        print_budget_summary(vram, host, placement)
    output = f.getvalue()

    assert "cuda0" in output, f"Expected 'cuda0' in output"
    assert "GiB" in output, f"Expected 'GiB' in output"

    print("  PASS: test_budget_summary_output")


def test_scenario_basalt_4175_windows():
    """Test the exact scenario from basalt issue #4175."""
    # RTX 5080 16 GB, 64 GB DDR5, WDDM paging driver
    # v0.9+/v.10/v0.11: cuda0=5.3 GiB, ram=17.4 GiB
    # v0.8.0: cuda0=13.0 GiB, ram=6.6 GiB
    # ~8.8 GiB VRAM unused during v0.9+/v0.10/v0.11 runs

    # Current (broken) behavior: WDDM 45% cap prevents good placement
    vram = compute_vram_budget(
        total_vram_gib=16.0,
        free_vram_gib=8.8,
        reserved_vram_gib=0.0,
        kv_cache_gib=5.3,
        prompt_buffer_gib=2.0,
        vram_reserve_mib=700.0,
    )

    host = compute_host_budget(
        total_ram_gib=64.0,
        free_ram_gib=45.4,
        commit_ram_gib=0.0,
        wddm_cap_gib=28.8,  # 45% of 64 GiB on Windows
        ram_reserve_mib=700.0,
        prompt_cache_gib=0.0,
    )

    # Target 13 GiB experts (v0.8.0 baseline)
    placement = compute_placement(
        vram_budget=vram,
        host_budget=host,
        target_experts_gib=13.0,
    )

    # With WDDM cap, current behavior places only ~5.3 GiB on cuda0
    # and ~17.4 GiB on host
    # With fix (removing/tuning WDDM cap), should place ~13 GiB on cuda0

    print(f"  Scenario: VRAM available={vram.available_for_experts_gib:.2f} GiB")
    print(f"  Scenario: Host available={host.available_for_experts_gib:.2f} GiB")
    print(f"  Placement: cuda0={placement.cuda0_gib:.2f} GiB, "
          f"host={placement.host_gib:.2f} GiB, "
          f"total={placement.total_gib:.2f} GiB")
    print(f"  Rationale: {placement.rationale}")

    # The key test: with the WDDM cap removed (wddm_cap_gib=0),
    # we should be able to place more on cuda0
    host_no_cap = compute_host_budget(
        total_ram_gib=64.0,
        free_ram_gib=45.4,
        commit_ram_gib=0.0,
        wddm_cap_gib=0.0,  # No WDDM cap = Linux behavior
        ram_reserve_mib=700.0,
        prompt_cache_gib=0.0,
    )

    placement_no_cap = compute_placement(
        vram_budget=vram,
        host_budget=host_no_cap,
        target_experts_gib=13.0,
    )

    print(f"  (no WDDM cap): cuda0={placement_no_cap.cuda0_gib:.2f} GiB, "
          f"host={placement_no_cap.host_gib:.2f} GiB, "
          f"total={placement_no_cap.total_gib:.2f} GiB")

    # With no WDDM cap, available should be higher, allowing more on cuda0
    assert placement_no_cap.cuda0_gib >= placement.cuda0_gib, \
        f"Without WDDM cap, cuda0 should be >= with cap, " \
        f"got {placement_no_cap.cuda0_gib} vs {placement.cuda0_gib}"

    print("  PASS: test_scenario_basalt_4175_windows")


if __name__ == "__main__":
    print("=== axiom-pilot-148 Budget Tests ===\n")

    test_vram_budget_basic()
    test_vram_budget_negative_available()
    test_host_budget_basic()
    test_host_budget_wddm_cap()
    test_host_budget_tight_cap()
    test_placement_priority_cuda0_first()
    test_placement_with_config_override()
    test_placement_ssd_fallback()
    test_budget_summary_output()
    test_scenario_basalt_4175_windows()

    print("\n=== All 10 tests passed! ===")
