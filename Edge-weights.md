# Edge weights

> [!TIP]
> **In short:** by default every neighbour edge pulls alike, as in the published method. Two opt-in options weight the edges instead. Both keep more of each neighbourhood on the image datasets, at some cost in class purity over large neighbourhoods.

| Option | Weight of an edge | Best for | Cost |
|---|---|---|---|
| `shared_neighbors=15` | Jaccard overlap of its two points' neighbourhoods | images, and especially optimizer mode | `cf100` falls by 0.016–0.037 |
| `rank_decay=0.5` | r^-0.5 for the r-th nearest neighbour | images | hurts uniform data such as a grid |

Both are scaled to a mean of 1, and with both on the two weights multiply.

## Shared-neighbour weights

With `shared_neighbors=15`, each edge is weighted by the Jaccard overlap of two neighbourhoods: each of its points and that point's 15 nearest neighbours. Edges inside dense groups then pull harder, and edges that bridge two groups pull less.

- **Where:** in both phases and with an optimizer.
- **Neighbours:** when FVHD searches the neighbours itself it finds at least 15. A graph you pass with fewer columns gives weights from the columns it has.
- **Cost:** about 0.1 s for 60,000 points.

### Results

In the default mode (5 seeds), the weights keep more of each neighbourhood and some global structure on the images, at a cost in `cf100`:

| | `Q_NX(15)` | `AUC R_NX` | `triplet` | `cf100` |
|---|---|---|---|---|
| MNIST | 0.231 → 0.284 | 0.262 → 0.295 | 0.632 → 0.647 | 0.959 → 0.943 |
| EMNIST | 0.246 → 0.285 | 0.225 → 0.243 | 0.617 → 0.631 | 0.621 → 0.584 |
| Digits | 0.447 → 0.478 | 0.374 → 0.392 | 0.695 → 0.703 | 0.934 → 0.912 |
| Grid | 0.789 → 0.747 | 0.786 → 0.771 | 0.976 → 0.978 | – |
| Torus | 0.638 → 0.645 | 0.619 → 0.618 | 0.961 → 0.963 | – |

With Adam (`lr=0.1`, 3 seeds) they help more. `cf10` rises:
- from 0.864 to 0.903 on MNIST;
- from 0.246 to 0.314 on EMNIST;
- from 0.964 to 0.976 on the digits.

> [!NOTE]
> The option is off by default for two reasons. It was tested on these five datasets only, and it adds weights to the binary graph of the published method.

<details>
<summary>UMAP-style weights, compared (3 seeds)</summary>

UMAP-style weights are the fuzzy union of membership strengths from 15-neighbour distances.

- **Against the Jaccard weights:** they lost less class purity (EMNIST `cf100` 0.612 against 0.584), but gained less (MNIST `Q_NX(15)` 0.255 against 0.282).
- **Against Jaccard weights raised to the power 0.5**, which land at almost the same point:
  - 0.008–0.019 higher in `AUC R_NX` on the images and the torus;
  - lower in `Q_NX(15)` on the grid (0.737 against 0.763) and the torus (0.619 against 0.644).
- **Inputs:** they also need the neighbour distances, so FVHD offers only the Jaccard weights.

</details>

## Rank weights

With `rank_decay=a`, the edge to a point's r-th nearest neighbour is weighted by r^-a, scaled to a mean of 1, so the nearest neighbours pull hardest.

- **Storage:** alone, it is one weight per column of the graph.
- **Where it acts:** mostly in the late phase, where the pull of every edge has the same size.
- **Input:** `nn_idx` must be in order of distance.

### Results

From the defaults to `rank_decay=0.5` (5 seeds):

| | `cf10` | `cf100` | `Q_NX(15)` | `AUC R_NX` | `triplet` |
|---|---|---|---|---|---|
| MNIST | 0.961 → 0.961 | 0.952 → 0.950 | 0.266 → 0.274 | 0.302 → 0.321 | 0.650 → 0.652 |
| EMNIST | 0.672 → 0.672 | 0.598 → 0.581 | 0.274 → 0.278 | 0.248 → 0.267 | 0.629 → 0.632 |
| Digits | 0.982 → 0.983 | 0.920 → 0.921 | 0.490 → 0.501 | 0.406 → 0.431 | 0.714 → 0.715 |
| Grid | – | – | 0.817 → 0.791 | 0.808 → 0.794 | 0.978 → 0.978 |
| Torus | – | – | 0.641 → 0.632 | 0.629 → 0.646 | 0.962 → 0.963 |

- **Gains:** more of each neighbourhood is kept on the images.
- **Costs:** class purity over large neighbourhoods on EMNIST (`cf100` −0.017).

> [!WARNING]
> The weights are off by default because they hurt uniform data. A grid point's 8 neighbours are 4 ties at distance 1 and 4 at √2. The rank among ties is arbitrary, so the pull turns lopsided.

`rank_decay=1` went further on MNIST (`AUC R_NX` 0.324 against 0.297, 3 seeds, without `spread`), but lowered `cf10` to 0.945 and EMNIST `cf100` to 0.523.

### A gentler setting

`rank_decay=0.25` gives about half the gain of 0.5, and leaves uniform data almost untouched. Changes against the defaults (3 seeds):

| | MNIST `AUC R_NX` | EMNIST `AUC R_NX` | EMNIST `cf100` | grid `Q_NX(15)` | torus `Q_NX(15)` |
|---|---|---|---|---|---|
| `rank_decay=0.5` | +0.019 | +0.019 | −0.018 | −0.026 | −0.008 |
| `rank_decay=0.25` | +0.010 | +0.010 | −0.004 | −0.004 | −0.002 |

Use it when the data may have uniform regions as well as clusters.

<details>
<summary>Distance-aware weights, compared (3 seeds)</summary>

Weights from each edge's length, `exp(−(d − ρ) / σ)`, with ρ the distance to the point's nearest neighbour, keep ties equal. They were tested as a way to keep the gain of rank weights without hurting the grid ([#65](https://github.com/langMonk/FVHD/issues/65)).

- **Grid:** at the gain of `rank_decay=0.5`, its `Q_NX(15)` loss shrank from −0.026 to −0.005.
- **Torus:** it lost more, −0.012 against −0.008. Its neighbours have no ties, so the weights still decay.
- **Class purity:** EMNIST `cf100` fell as much as with rank weights, or more.
- **At equal strength:** they scored within 0.002 of `rank_decay=0.25` everywhere.
- **Inputs:** they need the neighbour distances, which a passed `nn_idx` does not have, so FVHD offers only rank weights.

</details>

---
← [Late phase](Late-phase) · [Method](Method) · [Cauchy kernel](Cauchy-kernel) →
