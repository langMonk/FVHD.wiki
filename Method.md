# Method

> [!TIP]
> **In short:** every epoch pulls each point toward its `nn` nearest neighbours and pushes or pulls it toward `rn` random partners, so an epoch costs O(N · (nn + rn)). The last 300 epochs switch to a **late phase** that tightens each class. This page is the overview; each part has its own page with the evidence.

The method comes from the ICCS 2020 and ICCS 2023 papers listed in the [README](https://github.com/langMonk/FVHD#references). This implementation goes further in several places, each listed below.

## One epoch

```mermaid
flowchart LR
    subgraph forces ["Force on each point"]
        direction TB
        N["Neighbour edges<br/>pull together"]
        R["Random pairs<br/>toward a target distance"]
        D["spread, late phase only<br/>out of crowded places"]
    end
    forces --> V["Momentum<br/>v = 0.9 v − 0.3 F"] --> C["Speed cap<br/>speed ≤ 1"] --> S["Step<br/>x += eta · v"]
    classDef late stroke-dasharray: 4 3
    class D late
```

## Forces

Without an optimizer, the forces follow the gradient of the stress:

```
stress = Σ over neighbour pairs of d²  +  c · Σ over random pairs of (t − d)²
```

- `d` is a distance in the embedding, and `t` is the target distance of a random pair.
- **Momentum:** each point's velocity becomes `0.9 * velocity - 0.3 * force`.
- **Step:** the point moves by `eta * velocity`, with `eta` set by `schedule`; by default it decays linearly to 0.
- **Speed cap:** with `velocity_limit`, the speed is capped at 1 and damped by 5% every epoch.

## The two phases

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/wiki/langMonk/FVHD/images/phases-dark.png">
  <img alt="Three MNIST embeddings: the main phase alone gives overlapping blobs, the late phase gives thin separated curves, and spread gives separated clusters with area" src="https://raw.githubusercontent.com/wiki/langMonk/FVHD/images/phases-light.png">
</picture>

| | Main phase | Late phase |
|---|---|---|
| Epochs, by default | first 1,700 | last 300 (`mutual_neighbors_epochs`) |
| Neighbour pull | all `nn` edges, grows with distance | mutual edges both ways, the others one way; constant size, falling beyond 8% of the width |
| Random pairs | toward their targets | keep pushing, averaged over epochs |
| `spread` | – | pushes points out of crowded places |
| Keeps | global structure | class separation |

## What each piece is worth

Each row turns one part off, or one option on, starting from the defaults:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/wiki/langMonk/FVHD/images/ablation-dark.png">
  <img alt="Heatmap of score changes on MNIST and EMNIST when each option changes from the defaults" src="https://raw.githubusercontent.com/wiki/langMonk/FVHD/images/ablation-light.png">
</picture>

- **The late phase** gives most of the class separation, and costs some global structure.
- **`spread`** adds neighbourhood quality at no cost in `cf10`.
- **Distance targets** (against the published unit targets) add global structure.
- **`rank_decay`** helps the images but hurts uniform data, so it is off by default.

## Random-pair targets

- **Published method:** every random pair is pulled to distance 1.
- **Default here (`rn_targets="distance"`):** the target is the pair's distance in `X`, raised to the power 1.5 and scaled to a mean of 1. Clusters land as far apart as they are in `X`.
- **Effect:** global structure (`triplet`, `spearman`) rises on every dataset, and `cf10` moves by at most 0.002.

→ [Random-pair targets](Random-pair-targets): how pairs are drawn, the exponent and the alternatives.

## Late phase

- **When:** the last `mutual_neighbors_epochs` epochs, 300 by default.
- **Pull:** mutual neighbours pull each other, and the other neighbours pull one way at a quarter of the weight, with a force of constant size up to 8% of the layout's width.
- **Push:** random pairs keep pushing, with a running average of their force.
- **Effect:** MNIST `cf10` rises from 0.648 to 0.962. Set `mutual_neighbors_epochs=None` when global structure matters more than the classes.

→ [Late phase](Late-phase#late-phase): the mutual filter, one-way edges, the averaged push and why it works this way.

## Spread

- **What:** in the late phase, every point is pushed down the gradient of the layout's density, so classes keep their area instead of shrinking into thin curves.
- **Default:** `spread=0.5`, in 2 dimensions only.
- **Cost:** about 3% of a fit.

→ [Late phase § Spread](Late-phase#spread): the grid algorithm, the evidence and the alternatives.

## Cauchy kernel

- **What:** `kernel="cauchy"` replaces the stress with heavy-tailed terms in the style of Neg-t-SNE.
- **Trade-off:** a little more class purity, much less global structure, and 12% slower.
- **Default:** off.

→ [Cauchy kernel](Cauchy-kernel): the loss, the force curves and the results.

## Shared-neighbour weights

- **What:** `shared_neighbors=15` weights each edge by the Jaccard overlap of its two points' neighbourhoods.
- **Trade-off:** more of each neighbourhood is kept, at a cost in `cf100`.
- **Default:** off.

→ [Edge weights § Shared-neighbour weights](Edge-weights#shared-neighbour-weights)

## Rank weights

- **What:** `rank_decay=a` weights the edge to the r-th nearest neighbour by r^-a.
- **Trade-off:** it helps the image datasets and hurts uniform data such as a grid.
- **Default:** off.

→ [Edge weights § Rank weights](Edge-weights#rank-weights)

## Optimizer mode

With `optimizer=torch.optim.Adam`, or any other optimizer class, autograd minimises the same stress, or the Cauchy loss, instead of the force-directed step.

| | |
|---|---|
| Loss given to the optimizer | `stress / (2 * nn)`, so a plain SGD step moves each point by `lr * force / nn` whatever the number of points |
| Learning rate | start with `lr=0.1` for SGD and Adam; SGD at `lr=1` diverged on every benchmark dataset, and `fit` raises an error when that happens |
| Random pairs | fixed; `schedule` and the late phase do not apply |
| `c` | 0.1 even with distance targets: with `c=2`, Adam lowered MNIST `cf10` to 0.629 |

> [!NOTE]
> Prefer the default mode. It gave clearly better class purity than Adam or SGD on MNIST and EMNIST, and higher `AUC R_NX` on every benchmark dataset except the small digits set. The Cauchy kernel suits Adam better than the stress does (MNIST `cf10` 0.950 against 0.865, 1 seed), but still stays below the 0.964 of the default mode.
