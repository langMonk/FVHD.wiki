# Parameters

> [!TIP]
> **In short:** the defaults suit most data. The options you are most likely to change are `device`, `nn`, `epochs`, `mutual_neighbors_epochs` and `random_state`.

Pass options as keyword arguments, or keep them in one object with `FVHD(config=FVHDConfig(...))`. You cannot combine the two.

## Layout

| Option | Default | What it does | More |
|---|---|---|---|
| `n_components` | 2 | Output dimensionality | |
| `nn` | 8 | Nearest neighbours of each point | [Choosing `nn` and `c`](#choosing-nn-and-c) |
| `rn` | 2 | Random partners of each point per epoch | |
| `rn_resample_every` | 1 | Epochs between new random partners. `0` draws them once, as in the published method. Ignored with an `optimizer`, which keeps them fixed | |
| `c` | `None` | Weight of the random pairs. `None` picks 2 for distance targets, 0.1 for unit targets or with an `optimizer`, and 30 for `kernel="cauchy"` | |
| `rn_targets` | `"distance"` | Target distance of a random pair: `"distance"`, its distance in `X` scaled to a mean of 1, or `"unit"`, always 1. Ignored with `kernel="cauchy"` | [Random-pair targets](Random-pair-targets) |
| `rn_target_exponent` | 1.5 | Power of a pair's distance in `X` before the targets are scaled to a mean of 1; 1 keeps them proportional. Only with distance targets | [The exponent](Random-pair-targets#the-exponent) |
| `kernel` | `"stress"` | Force along the edges: `"stress"` or the heavy-tailed `"cauchy"` | [Cauchy kernel](Cauchy-kernel) |
| `mutual_neighbors_epochs` | 300 | Length of the late phase, in epochs. `None` turns it off. Ignored with an `optimizer` | [Late phase](Late-phase) |
| `spread` | 0.5 | How hard the late phase pushes points out of crowded places. `None` or 0 turns it off. Only with `n_components=2` | [Spread](Late-phase#spread) |
| `mutual_helper_factor` | 4 | Neighbours searched to tell which late-phase edges are mutual, in multiples of `nn` | [Late phase](Late-phase#late-phase) |
| `shared_neighbors` | `None` | Weight each edge by the neighbours its two points share, counting this many per point (at least `nn`). `None` turns it off | [Shared-neighbour weights](Edge-weights#shared-neighbour-weights) |
| `rank_decay` | `None` | Weight the edge to a point's r-th nearest neighbour by r^-`rank_decay`, scaled to a mean of 1. Multiplies the `shared_neighbors` weights | [Rank weights](Edge-weights#rank-weights) |

## Optimisation

| Option | Default | What it does | More |
|---|---|---|---|
| `epochs` | 2000 | Number of epochs | [Choosing `epochs`](#choosing-epochs) |
| `eta` | 0.2 | Initial step size | |
| `schedule` | `"linear"` | How the step size changes: `"linear"` decay to zero, `"cosine"`, `"constant"` or `"autoadapt"` | see below |
| `velocity_limit` | `True` | Cap the speed of every point | [Forces](Method#forces) |
| `init` | `"pca"` | Starting layout: `"pca"`, `"random"` or an array of shape `(N, n_components)` | [Starting layout](#starting-layout) |
| `random_state` | `None` | Seed for the start and the random partners. `None` follows `torch.manual_seed` | [Behaviour](#behaviour) |
| `optimizer`, `optimizer_kwargs` | `None` | A PyTorch optimizer class and its arguments, used instead of the force-directed step | [Optimizer mode](Method#optimizer-mode) |
| `autoadapt` | – | Deprecated. `True` selects `schedule="autoadapt"`, `False` selects `schedule="constant"` | |

> [!WARNING]
> `schedule="autoadapt"` was tuned for unit targets. With distance targets its step size stays at the maximum and never settles.

## Neighbour search

| Option | Default | What it does | More |
|---|---|---|---|
| `metric` | `"euclidean"` | Distance in `X`. Distance targets support `euclidean`, `l2`, `minkowski` (with p = 2), `sqeuclidean`, `manhattan`, `l1`, `cityblock`, `chebyshev`, `cosine` and `precomputed`. With another metric, set `rn_targets="unit"` | |
| `knn_backend` | `"auto"` | `"auto"`, `"exact"` or `"nndescent"` | [Search](Neighbour-graphs#search) |
| `memory` | `None` | Folder or `joblib.Memory` that caches the search between fits | [Neighbour graphs](Neighbour-graphs#making-the-search-cheaper) |
| `n_jobs` | -1 | Threads for the search and the CPU kernel; -1 is all cores. The kernel uses only the performance cores of Apple silicon | [CPU](Performance#cpu) |

## Device

| Option | Default | What it does | More |
|---|---|---|---|
| `device` | `"cpu"` | `"cpu"`, `"cuda"`, `"mps"`, or `"auto"`, which picks one by the hardware and the size of the fit and records it in `device_` | [Choosing a device](Performance#choosing-a-device) |
| `compile` | `None` | Run a compiled step: the Numba kernel on the CPU, a Metal kernel on MPS, `torch.compile` otherwise. `None` decides by the device and the size of the fit. Ignored with an `optimizer` | [GPU](Performance#gpu) |
| `verbose` | `True` | Print the stress every 100 epochs | |

## Behaviour

- **scikit-learn conventions:** the constructor only stores parameters, and `fit` checks them.
- **No `transform`:** like scikit-learn's `MDS`, FVHD has none, so in a pipeline it can only be the last step.
- **Output:** `fit_transform` returns a NumPy array.
- **Repeatability:** the same `random_state` gives the same embedding on the CPU, with any number of threads, and on MPS with the Metal kernel; the two differ from each other. With `torch.compile` or on CUDA the start is the same too, but forces are summed in a varying order, so the result differs slightly between runs.

## Starting layout

`init="pca"` scales the first principal components to a standard deviation of 1 and adds a tiny random jitter, so that duplicate points do not start at the same position. If PCA is impossible, because the data is constant or has fewer columns than `n_components`, the start is random.

Every fit starts afresh. To continue from an earlier embedding, pass it as `init`:

```python
longer = FVHD(init=embedding, epochs=500).fit_transform(X)
```

## Choosing `nn` and `c`

The defaults were picked on MNIST, EMNIST, a 2D grid and a torus.

| Change | Effect |
|---|---|
| `nn=5` | more global structure and higher `AUC R_NX`, but lower class purity: `cf10` 0.952 on MNIST and 0.664 on EMNIST, against 0.964 and 0.674 |
| `c=0.1` with `rn_targets="unit"` | best for the grid and the torus |
| `c` of 1–2 with `rn_targets="unit"` | better on EMNIST and the digits |

> [!WARNING]
> Fitting warns if the largest connected part of the neighbour graph holds less than 90% of the points. Parts that are not connected land arbitrarily relative to each other, so raise `nn`. The smallest `nn` that connects the graph is a lower limit, not a good choice: on the same data it scored below `nn=8`.

## Choosing `epochs`

> [!TIP]
> **In short:** keep 2000 for the best class separation. For a quicker look, `epochs=1000, mutual_neighbors_epochs=200` shortens the embedding by 24–44% and the whole fit by 7–24%, at a small cost in class purity.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/wiki/langMonk/FVHD/images/epochs-dark.png">
  <img alt="Change in cf10, cf100 and triplet accuracy on MNIST and EMNIST from 500 to 2000 epochs: class purity falls with fewer epochs, most on EMNIST, and triplet accuracy rises slightly" src="https://raw.githubusercontent.com/wiki/langMonk/FVHD/images/epochs-light.png">
</picture>

| | Default: 2000 epochs, 300 late | Fast: 1000 epochs, 200 late |
|---|---|---|
| MNIST fit, graph cached, MPS | 0.21 s | 0.14 s |
| MNIST fit, graph cached, CPU | 0.94 s | 0.53 s |
| EMNIST ByClass embedding, MPS | 2.4 s | 1.9 s |
| MNIST `cf10` / `cf100` | 0.961 / 0.952 | 0.960 / 0.950 |
| EMNIST `cf10` / `cf100` | 0.671 / 0.598 | 0.665 / 0.587 |
| EMNIST ByClass `cf10` / `AUC R_NX` | 0.723 / 0.230 | 0.705 / 0.219 |
| `triplet`, MNIST / EMNIST | 0.650 / 0.629 | 0.652 / 0.630 |

The quality rows are 5 seeds, except ByClass, which is 1 seed. The times are medians of compiled fits, 10 on MNIST and 3 on ByClass.

**Why 2000 stays the default:**
- **Class purity:** every shorter setting loses it on MNIST and EMNIST by more than one seed standard deviation. Even 1500 epochs lowers EMNIST `cf10` by 0.003 and `cf100` by 0.007.
- **Large data:** the loss grows with the size of the data. On EMNIST ByClass, `cf10` falls by 0.018.
- **Small saving on small data:** the neighbour search takes most of a small fit. On MNIST it takes 0.8 s, so halving the epochs shortens the whole fit only from 1.0 to 0.9 s on MPS, and from 1.7 to 1.3 s on the CPU.
- **What gains:** global structure (`triplet`, `spearman`) rises slightly with fewer epochs. The grid, the torus and the digits score the same from 500 to 2000 epochs.

**Length of the late phase:** at 1000 epochs, 200 and 300 late epochs scored alike. 150 lost more EMNIST `cf100` (0.580 against 0.587).

> [!NOTE]
> With `torch.compile`, as on MPS in other than 2 or 3 dimensions, `compile=None` can leave a shorter fit uncompiled (see [GPU](Performance#torchcompile)). Pass `compile=True` there with the fast setting.

The sweep is in [`epochs`](https://github.com/langMonk/FVHD/blob/main/benchmarks/results/epochs.md) and [`epochs-byclass`](https://github.com/langMonk/FVHD/blob/main/benchmarks/results/epochs-byclass.md).
