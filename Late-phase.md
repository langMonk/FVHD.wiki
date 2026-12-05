# Late phase and spread

> [!TIP]
> **In short:** the last 300 epochs pull only mutual neighbours together, with a force of constant size. This separates the classes: MNIST `cf10` rises from 0.648 to 0.961. `spread` then pushes points out of crowded places, so each class keeps its area instead of shrinking into a thin curve. Options: `mutual_neighbors_epochs`, `mutual_helper_factor`, `spread`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/wiki/langMonk/FVHD/images/phases-dark.png">
  <img alt="Three MNIST embeddings: the main phase alone, the late phase without spread, and the defaults" src="https://raw.githubusercontent.com/wiki/langMonk/FVHD/images/phases-light.png">
</picture>

## Late phase

For the last `mutual_neighbors_epochs` epochs (300 by default), three things change.

**1. Only mutual neighbours attract.**
- A neighbour counts as mutual if the point is among its `nn * mutual_helper_factor` nearest neighbours (32 by default).
- The pull has a constant size, whatever the distance.
- In the mutual graph, which has the shape of the neighbour graph, a neighbour that is not mutual is replaced by the point's own index and exerts no force.
- A graph you pass needs `nn * mutual_helper_factor` columns for the full filter. With fewer, the filter uses the columns it has.

**2. Random pairs keep pushing, averaged over epochs.**
- Each epoch's push counts 0.1 against 0.9 for the average so far, which starts from the first late push.
- Against the strong late pull, two fresh partners per point add noise as large as the mean push itself. The average removes that noise.

**3. [`spread`](#spread) pushes points out of crowded places**, if it is on.

### What it costs

The phase sharpens the classes at the cost of global structure (5 seeds):

| | `cf10` | `triplet` |
|---|---|---|
| MNIST | 0.648 → 0.961 | 0.705 → 0.650 |
| EMNIST | 0.166 → 0.672 | 0.678 → 0.629 |

> [!NOTE]
> Without the late phase, FVHD keeps more global structure than PCA: triplet accuracy is 0.705 on MNIST and 0.678 on EMNIST, against 0.690 and 0.674 for PCA. Set `mutual_neighbors_epochs=None` when that matters more than the classes.

### Why it works this way

<details>
<summary><b>The push is averaged</b></summary>

- **Before `spread`** (3 seeds), the average beat each epoch's own push:
  - `Q_NX(15)`: 0.229 → 0.246 on MNIST and 0.246 → 0.255 on EMNIST.
  - `AUC R_NX`: 0.262 → 0.270 and 0.225 → 0.229.
  - MNIST `trust15`: 0.962 → 0.968.
  - `cf100` fell by 0.001 and 0.005.
- **Weights** of 0.8 and 0.95 on the past scored alike.
- **With `spread`** (5 seeds), which takes over most of the gain, the average still raised `Q_NX(15)` by 0.005 on MNIST and 0.003 on EMNIST, and lowered it by 0.003 on the torus.
- **With other options** (3 seeds), it made no difference with `kernel="cauchy"` or `rn_targets="unit"`. With `shared_neighbors=15` it lowered `cf100` from 0.926 to 0.905 on MNIST and from 0.552 to 0.526 on EMNIST.

</details>

<details>
<summary><b>The random pairs keep pushing</b></summary>

Turning them off for the late phase (3 seeds) left `cf10` unchanged, but:
- triplet accuracy fell from 0.631 to 0.621 on MNIST and from 0.617 to 0.596 on EMNIST;
- `AUC R_NX` fell from 0.262 to 0.251 and from 0.224 to 0.210.

</details>

<details>
<summary><b>The force follows the Euclidean distance</b>, not the L1 norm of ICCS 2023</summary>

- A true Manhattan force and a Huber-like force both scored lower on MNIST, EMNIST and the torus, and higher only on the grid.
- Many points move at the speed cap here, so the decaying step size sets how far they move. 600 late epochs scored like 300.

</details>

<details>
<summary><b>The filter keeps the edges whose points list each other</b></summary>

viskit's `Reverse` generator does the opposite: it keeps the one-sided edges, unless all of a point's edges are mutual. Against the mutual filter (3 seeds):

| `cf10` | Mutual filter | `Reverse` | No filter |
|---|---|---|---|
| MNIST | **0.964** | 0.935 | 0.959 |
| EMNIST | **0.674** | 0.604 | 0.643 |
| Digits | **0.985** | 0.969 | 0.982 |

`Reverse` raised triplet accuracy by at most 0.007.

</details>

## Spread

The mutual neighbours pull each class together with forces of constant size, which can shrink a class into a thin curve (the middle panel above). With `spread` (0.5 by default) every point is also pushed down the gradient of the layout's density. Crowded places thin out, and the classes keep their area.

```mermaid
flowchart TB
    A["Late phase starts:<br/>fix a grid of about √N × √N cells<br/>over the 0.1–99.9% quantiles"] --> B["Every 4 epochs:<br/>spread each point over its<br/>4 nearest grid nodes"]
    B --> C["Blur with a one-cell Gaussian<br/>and take the slope:<br/>density gradient per cell"]
    C --> D["Every epoch:<br/>each point reads the gradient<br/>and adds spread × gradient<br/>to its force"]
    D -->|4 epochs later| B
```

| | |
|---|---|
| Grid | about √N × √N cells, 16 to 1,024 a side; it stays put, and points outside it feel no force |
| Density | cloud in cell, relative to the mean count, so the same `spread` suits 2,000 points and 800,000 |
| Gradient | one convolution with the slopes of a Gaussian of one cell |
| Cost | O(N + cells) per refresh; on 60,000 points a fit takes about 3% longer |
| Limits | 2 dimensions only; nothing without the late phase |

FIt-SNE interpolates t-SNE's repulsion on a grid in a similar way.

### Results

From `spread=None` to the default (5 seeds):

| | `cf10` | `cf100` | `Q_NX(15)` | `AUC R_NX` | `triplet` |
|---|---|---|---|---|---|
| MNIST | 0.962 → 0.961 | 0.954 → 0.952 | 0.249 → 0.266 | 0.275 → 0.302 | 0.642 → 0.650 |
| EMNIST | 0.670 → 0.672 | 0.607 → 0.598 | 0.257 → 0.274 | 0.232 → 0.248 | 0.627 → 0.629 |
| Digits | 0.982 → 0.982 | 0.922 → 0.920 | 0.455 → 0.490 | 0.383 → 0.406 | 0.705 → 0.714 |
| Grid | – | – | 0.796 → 0.817 | 0.790 → 0.808 | 0.976 → 0.978 |
| Torus | – | – | 0.638 → 0.641 | 0.623 → 0.629 | 0.960 → 0.962 |

- **Gains:** `Q_NX(15)` and `AUC R_NX` rise on all five datasets, and the classes stay as pure in their 10 nearest neighbours.
- **Costs:** class purity over large neighbourhoods falls where classes overlap, as on EMNIST (`cf100` −0.009).

<details>
<summary>Alternatives, 3 seeds unless noted</summary>

| Tried | Result |
|---|---|
| **`spread=1`** | raised the grid's `Q_NX(15)` to 0.827 and the digits' to 0.504, but lowered EMNIST `cf100` to 0.588 (5 seeds) |
| **`spread=2`** | lowered EMNIST `cf10` to 0.662 |
| **A density every epoch** | scored like every 4 epochs |
| **Every 8 or 16 epochs** | lost 0.006 or 0.024 of MNIST `Q_NX(15)` |
| **In both phases** | scored as in the late phase alone, and took longer |

</details>

---
← [Random-pair targets](Random-pair-targets) · [Method](Method) · [Edge weights](Edge-weights) →
