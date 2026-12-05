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
| `mutual_helper_factor` | 4 | Size of the late-phase helper graph, in multiples of `nn` | [Late phase](Late-phase#late-phase) |
| `shared_neighbors` | `None` | Weight each edge by the neighbours its two points share, counting this many per point (at least `nn`). `None` turns it off | [Shared-neighbour weights](Edge-weights#shared-neighbour-weights) |
| `rank_decay` | `None` | Weight the edge to a point's r-th nearest neighbour by r^-`rank_decay`, scaled to a mean of 1. Multiplies the `shared_neighbors` weights | [Rank weights](Edge-weights#rank-weights) |

## Optimisation

| Option | Default | What it does | More |
|---|---|---|---|
| `epochs` | 2000 | Number of epochs | |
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
| `compile` | `None` | Run a compiled step: the Numba kernel on the CPU, `torch.compile` on a GPU. `None` decides by the device and the size of the fit. Ignored with an `optimizer` | [GPU](Performance#gpu) |
| `verbose` | `True` | Print the stress every 100 epochs | |

## Behaviour

- **scikit-learn conventions:** the constructor only stores parameters, and `fit` checks them.
- **No `transform`:** like scikit-learn's `MDS`, FVHD has none, so in a pipeline it can only be the last step.
- **Output:** `fit_transform` returns a NumPy array.
- **Repeatability:** the same `random_state` gives the same embedding on the CPU, with any number of threads. On a GPU the start is the same too, but forces are summed in a varying order, so the result differs slightly between runs.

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
