# Preprocessing data statistics

Cuts applied: |MLat| in [40.0, 90.0] deg, causal OMNI propagation lag = 30 min.

## Loader-stage row counts (raw -> after MLat filter)

| Source | Raw rows | After |MLat| cut | Dropped |
|---|---|---|---|
| nightside | 646,955 | 646,150 | 805 |
| dayside | 567,277 | 566,982 | 295 |

## OMNI causal merge

| Source | Pre-merge | Post-merge | Dropped (no OMNI in tolerance) |
|---|---|---|---|
| nightside | 646,150 | 478,475 | 167,675 |
| dayside | 566,982 | 432,431 | 134,551 |

## Per-sector final size

| Sector | Final rows |
|---|---|
| dayside_north | 233,075 |
| dayside_south | 199,356 |
| nightside_north | 177,468 |
| nightside_south | 301,007 |
| global_north | 410,543 |
| global_south | 500,363 |

## Train / val / test split sizes

| Sector | Train | Val | Test |
|---|---|---|---|
| dayside_north | 125,774 | 46,686 | 60,615 |
| dayside_south | 113,179 | 37,446 | 48,731 |
| nightside_north | 113,563 | 28,882 | 35,023 |
| nightside_south | 175,881 | 52,892 | 72,234 |
| global_north | 239,337 | 75,568 | 95,638 |
| global_south | 289,060 | 90,338 | 120,965 |
