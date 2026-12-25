# Product development plan

Each round completes one feature or repair. Future items are planned, not implemented claims.

## Current round

memory-placement-budget

## Roadmap

### memory-placement-budget — Windows WDDM pinned-expert budget tunability

Status: in_progress

Acceptance:
- Config key --resident-budget-gib accepted and applied correctly
- Free VRAM + host RAM total capacity reported accurately
- Experts placed on cuda0 when total available allows

Implementation: `src/memory/budget.py - budget calculation and placement logic`, `src/memory/budget.py - CLI entry point with --resident-budget-gib flag`

Tests: `tests/test_budget.py - unit tests for budget calculations`

