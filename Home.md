# FVHD wiki

FVHD lays out a nearest-neighbour graph in 2 or 3 dimensions with a force-directed method.

- **It is fast.** Every epoch costs O(N), on the CPU, on CUDA or on an Apple silicon GPU (MPS).
- **It keeps global structure.** It keeps the order of distances between far-apart points better than UMAP and t-SNE.
- **It is small.** It keeps a binary graph of `nn` neighbours and a few random partners per point.

The [README](https://github.com/langMonk/FVHD#readme) covers installation and a first example. This wiki explains how the implementation works, what each option does, and the measurements behind the defaults.

```python
from fvhd import FVHD

embedding = FVHD(device="auto", random_state=0).fit_transform(X)  # X: (n_samples, n_features)
```

## What a fit does

```mermaid
flowchart TB
    subgraph build ["1 · Build the graph"]
        direction LR
        X[("X, n × d")] --> S["Neighbour search<br/>exact or NNDescent"] --> G["kNN graph<br/>nn = 8 per point"] --> O["Point order<br/>from 100,000 points"]
    end
    subgraph lay ["2 · Lay it out"]
        direction LR
        I["PCA start"] --> M["Main phase<br/>epochs 1–1,700"] --> L["Late phase<br/>last 300 epochs"] --> E[("Embedding, n × 2")]
    end
    build --> lay
```

- **[Neighbour graphs](Neighbour-graphs):** how the graph is found, or how to pass your own.
- **[Method](Method):** the forces, and what the main and late phases do.
- **[Performance](Performance):** devices, compiled steps, the point order and memory.

## How it compares

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/wiki/langMonk/FVHD/images/comparison-dark.png">
  <img alt="Bar charts of FVHD, UMAP and t-SNE on MNIST and EMNIST: class purity, neighbourhoods, global structure and time" src="https://raw.githubusercontent.com/wiki/langMonk/FVHD/images/comparison-light.png">
</picture>

FVHD separates classes nearly as well as t-SNE and keeps the most global structure. t-SNE keeps local neighbourhoods best, at 25–40 times the time. The [Benchmarks](Benchmarks) page has the full results and the metrics.

## Where to look

| I want to… | Page |
|---|---|
| Look up an option and its default | [Parameters](Parameters) |
| Understand the forces and the two phases | [Method](Method) |
| See why distance targets replaced unit targets | [Random-pair targets](Random-pair-targets) |
| See what the late phase and `spread` do to a layout | [Late phase](Late-phase) |
| Try the optional edge weights | [Edge weights](Edge-weights) |
| Try the heavy-tailed kernel | [Cauchy kernel](Cauchy-kernel) |
| Fit millions of points, or pass my own graph | [Neighbour graphs](Neighbour-graphs), [Performance](Performance) |
| Reproduce or extend the numbers | [Benchmarks](Benchmarks) |

All numbers come from `python -m benchmarks` on an Apple M4 Max (10 performance and 4 efficiency cores), as means over 5 seeds unless noted.
