# Cauchy kernel

> [!TIP]
> **In short:** `kernel="cauchy"` swaps the stress for heavy-tailed terms in the style of Neg-t-SNE, against the crowding that both ICCS papers describe. It keeps a little more class purity, but much less global structure, and it is 12% slower. The stress stays the default.

## The loss

```
loss = 2 · Σ over neighbour pairs of log(1 + d²/2)  +  c · 2 · Σ over random pairs of log(1 + 1/(1 + d²))
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/wiki/langMonk/FVHD/images/kernels-dark.png">
  <img alt="Force against distance for the stress and the Cauchy kernel: the Cauchy pull peaks near 1.4 and fades; its push stays small and fades fast" src="https://raw.githubusercontent.com/wiki/langMonk/FVHD/images/kernels-light.png">
</picture>

- **Neighbour pull:** near 0 it equals that of the stress. It peaks at 0.71 at distance √2, then fades as 1/d.
- **Random push:** it stays finite at distance 0 and fades as 1/d³.
- **No targets:** `rn_targets` does not apply, and `c` defaults to 30.
- **Unchanged:** the late phase, and the O(N) cost per epoch.

## Results

From the default stress to the Cauchy kernel (5 seeds):

| | `cf10` | `cf100` | `Q_NX(15)` | `AUC R_NX` | `triplet` | `spearman` |
|---|---|---|---|---|---|---|
| MNIST | 0.964 → 0.966 | 0.959 → 0.964 | 0.229 → 0.250 | 0.261 → 0.271 | 0.632 → 0.619 | 0.400 → 0.323 |
| EMNIST | 0.674 → 0.679 | 0.621 → 0.621 | 0.247 → 0.249 | 0.225 → 0.226 | 0.617 → 0.592 | 0.340 → 0.251 |
| Digits | 0.986 → 0.984 | 0.934 → 0.941 | 0.446 → 0.438 | 0.375 → 0.369 | 0.696 → 0.685 | 0.556 → 0.509 |
| Grid | – | – | 0.790 → 0.751 | 0.786 → 0.769 | 0.976 → 0.971 | 0.995 → 0.993 |
| Torus | – | – | 0.640 → 0.644 | 0.619 → 0.620 | 0.961 → 0.939 | 0.991 → 0.976 |

| The kernel wins on | The stress wins on |
|---|---|
| class purity, slightly | global structure, by far (`triplet`, `spearman`) |
| MNIST neighbourhoods (`Q_NX(15)`) | the grid and the digits |
| | speed |

<details>
<summary>Ways to use the kernel that scored lower (1–3 seeds)</summary>

| Tried | Result |
|---|---|
| **Without the late phase** | MNIST `cf10` 0.955 and EMNIST 0.565, against 0.966 and 0.679 |
| **The kernel's own pull in the late phase**, instead of the constant one | MNIST `cf10` 0.961, EMNIST 0.595 |
| **Stress first, kernel for the last 800 epochs** | grid `AUC R_NX` 0.599, torus triplet accuracy 0.818 |
| **`c` = 10** | keeps more of the torus (triplet 0.952 against 0.938), but less of the grid (`AUC R_NX` 0.746 against 0.769) |
| **`c` = 2** | too weak (digits triplet 0.650) |
| **Distance-weighted push**, each random pair pushed in proportion to its target | lowered the grid's `AUC R_NX` to 0.729 |
| **Adding the stress of the random pairs**, with targets scaled to the embedding | raised MNIST triplet accuracy to 0.637 but EMNIST only to 0.608; needed a weight of its own and was 20% slower |

</details>

---
← [Edge weights](Edge-weights) · [Method](Method)
