# Random-pair targets

> [!TIP]
> **In short:** a random pair is pulled or pushed toward its distance in `X`, not toward 1 as in the published method. Clusters then land about as far apart as they are in `X`, and global structure rises on every benchmark dataset. Options: `rn_targets`, `rn_target_exponent`, `c`, `rn`, `rn_resample_every`.

## How targets are set

| `rn_targets` | Target of a random pair | `c` by default |
|---|---|---|
| `"distance"` (default) | its distance in `X`, raised to `rn_target_exponent` (1.5) and scaled so the targets average 1 | 2 |
| `"unit"` | always 1, as in the published method | 0.1 |

The neighbour graph stays binary either way. Only the random pairs carry distances.

## How random partners are drawn

```mermaid
flowchart LR
    A{"Do the pairs<br/>need distances?"} -->|"yes: distance targets"| B["Pool of 32 partners per point<br/>distances computed once<br/>256 bytes per point"]
    B --> C["Each epoch draws rn<br/>columns of the pool"]
    A -->|"no: unit targets or Cauchy kernel"| D["Points in a random<br/>cyclic order, set once"]
    D --> E["Each epoch pairs every point<br/>with the points s places<br/>ahead and behind"]
```

- **Shifts:** with no pool, each epoch uses `rn` evenly spaced shifts `s` from a random start.
- **Fixed pairs:** partners passed as `rn_idx`, or drawn once with `rn_resample_every=0`, get their distances directly.

## Results

From unit targets with `c=0.1` to the defaults (5 seeds):

| | `cf10` | `cf100` | `Q_NX(15)` | `AUC R_NX` | `triplet` | `spearman` |
|---|---|---|---|---|---|---|
| MNIST | 0.966 → 0.964 | 0.962 → 0.959 | 0.218 → 0.229 | 0.247 → 0.261 | 0.610 → 0.632 | 0.302 → 0.400 |
| EMNIST | 0.672 → 0.674 | 0.617 → 0.621 | 0.239 → 0.247 | 0.210 → 0.225 | 0.590 → 0.617 | 0.213 → 0.340 |
| Digits | 0.986 → 0.986 | 0.941 → 0.934 | 0.390 → 0.446 | 0.339 → 0.375 | 0.672 → 0.696 | 0.486 → 0.556 |
| Grid | – | – | 0.687 → 0.790 | 0.694 → 0.786 | 0.939 → 0.976 | 0.973 → 0.995 |
| Torus | – | – | 0.643 → 0.640 | 0.607 → 0.619 | 0.947 → 0.961 | 0.984 → 0.991 |

- **Gains:** global structure (`triplet`, `spearman`) and `AUC R_NX` rise on every dataset.
- **Costs:** `cf10` changes by at most 0.002. `cf100` falls by up to 0.007, on the digits, where its spread over seeds is 0.010.
- **Time:** the fit takes about 8% longer.

## The exponent

`rn_target_exponent` raises each distance to a power before the scaling. Pairs far apart in `X` end up further apart in the embedding, and near ones closer. The default 1.5 trades a little class purity for global structure.

From 1 to 1.5, with the averaged late push (3 seeds):

| | `cf10` | `cf100` | `Q_NX(15)` | `triplet` | `spearman` |
|---|---|---|---|---|---|
| MNIST | 0.963 → 0.962 | 0.958 → 0.955 | 0.247 → 0.247 | 0.633 → 0.642 | 0.404 → 0.441 |
| EMNIST | 0.674 → 0.670 | 0.616 → 0.607 | 0.256 → 0.258 | 0.620 → 0.627 | 0.346 → 0.373 |
| Digits | 0.982 → 0.981 | 0.924 → 0.924 | 0.455 → 0.464 | 0.700 → 0.705 | 0.570 → 0.581 |
| Grid | – | – | 0.788 → 0.795 | 0.976 → 0.975 | 0.995 → 0.995 |
| Torus | – | – | 0.639 → 0.638 | 0.961 → 0.960 | 0.991 → 0.991 |

At 2, MNIST kept gaining (`triplet` 0.651), but two things got worse:
- EMNIST `cf10` fell to 0.665.
- The grid and the torus lost triplet accuracy (0.962 and 0.953), as their distances in `X` already match a flat layout.

## Alternatives that did not win

<details>
<summary>What else was tried, 3 seeds unless noted</summary>

| Tried | Result |
|---|---|
| **`c` = 1** | keeps the most class purity on EMNIST (`cf10` 0.681), but gains less triplet accuracy (+0.015 on MNIST) |
| **`c` = 3** | gains more triplet accuracy (+0.029), but lowers EMNIST `cf10` to 0.663 |
| **Two or three target levels**, from quantiles of the distances | slightly more class purity on EMNIST, but less global structure on four datasets, most on the grid (`AUC R_NX` 0.745 and 0.764 against 0.787) |
| **Pool of 16 or 64 partners** | scored like 32; 8 lowered MNIST `cf10` by 0.003 |
| **New partners every epoch** | scored like a pool (1 seed), but their distances cost 0.3–0.6 ms per epoch on MPS |
| **Mid-near pairs**, PaCMAP's third edge type | left triplet accuracy unchanged with unit targets (1 seed) |
| **`nn=5`, `rn=3` or 150 late epochs** | raise triplet accuracy further, but lower `cf10` on MNIST and EMNIST by 0.004–0.013 |

</details>

---
← [Method](Method) · [Late phase](Late-phase) →
