# Benchmarks

> [!TIP]
> **In short:** `python -m benchmarks` measures embedding quality and speed over several seeds. FVHD is compared with UMAP, t-SNE and PCA, and with its own earlier versions. Every number in this wiki comes from it, and the results are committed in [`benchmarks/results`](https://github.com/langMonk/FVHD/tree/main/benchmarks/results).

## Results at a glance

**Against UMAP and t-SNE** (60,000 points, 5 seeds):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/wiki/langMonk/FVHD/images/comparison-dark.png">
  <img alt="Bar charts of FVHD, UMAP and t-SNE on MNIST and EMNIST" src="https://raw.githubusercontent.com/wiki/langMonk/FVHD/images/comparison-light.png">
</picture>

![FVHD, UMAP and t-SNE embeddings of MNIST and EMNIST, one colour and label per class](https://raw.githubusercontent.com/langMonk/FVHD/main/benchmarks/results/fvhd-umap-tsne.png)

**At scale:** on all 814,255 images of EMNIST ByClass (1 seed):

| Method | Time | `cf10` | `AUC R_NX` | `triplet` |
|---|---|---|---|---|
| FVHD, MPS | **11.3 s** | 0.722 | 0.228 | **0.645** |
| FVHD, CPU | 18.1 s | 0.722 | 0.227 | **0.645** |
| UMAP | 84.2 s | 0.680 | 0.180 | 0.584 |
| t-SNE | 420 s | **0.734** | **0.258** | 0.595 |

**How FVHD got here**, with the defaults of each milestone:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/wiki/langMonk/FVHD/images/history-dark.png">
  <img alt="Line charts of FVHD's cf10, AUC R_NX, triplet accuracy and fit time across seven milestones from v0.2.0 to 6c61189" src="https://raw.githubusercontent.com/wiki/langMonk/FVHD/images/history-light.png">
</picture>

| Step | What changed | Effect |
|---|---|---|
| `v0.2.0` → `f01872e` | Fixes found by checking the code against the papers | Every score on MNIST, EMNIST, the grid and the torus rose, except EMNIST `spearman` (0.217 → 0.212), and the seeds vary much less. `cf10` 0.872 → 0.966 on MNIST and 0.510 → 0.672 on EMNIST; `AUC R_NX` 0.409 → 0.694 on the grid and 0.248 → 0.608 on the torus. The graph of 60,000 points took 1.1 s instead of 8.4 s |
| `f01872e` → `1764c44` | [Distance targets](Random-pair-targets) | Triplet accuracy rose on all five datasets, and `cf10` stayed within 0.002. MNIST embedded in 1.5 s instead of 4.0 s, as the velocity cap no longer waits for the host |
| `1764c44` → `5cf4bd6` | The device engine with a compiled step | Every score stayed within the seed spread. MNIST and EMNIST embedded in 0.2 s instead of 1.5 s on MPS, and the peak memory fell from 1.2 to 0.5 GiB per million points |
| `5cf4bd6` → `d490bb6` | Approximate search, the Numba kernel, shifted random pairs and the point order | Every score stayed within the seed spread, and the graph of MNIST took 0.8 s instead of 1.2 s |
| `d490bb6` → `d0f452f` | The [averaged late push](Late-phase#late-phase), [`rn_target_exponent=1.5`](Random-pair-targets#the-exponent) and [`spread=0.5`](Late-phase#spread) | `Q_NX(15)` and `AUC R_NX` rose on all five datasets: MNIST 0.230 → 0.266 and 0.261 → 0.302, EMNIST 0.245 → 0.274 and 0.224 → 0.248. Triplet accuracy rose too. `cf10` stayed within 0.003; `cf100` fell by 0.007 on MNIST and 0.023 on EMNIST. A fit of MNIST, graph and embedding, took 4% longer on MPS and 3% longer on the CPU |
| `d0f452f` → `6c61189` | The [Metal kernel](Performance#metal-kernel) on MPS | Every score stayed within the seed spread. MNIST and EMNIST embedded in 0.2 s instead of 0.3 s on MPS, EMNIST ByClass in 2.6 s instead of 3.3 s and HIGGS in 82 s instead of 136 s |

## Running

The reference methods are optional:

```bash
uv sync --group benchmark                            # UMAP, openTSNE, PaCMAP
uv sync --group benchmark --group benchmark-trimap   # TriMap too; needs a C++ compiler
```

This command produced the comparison in the README:

```bash
uv run python -m benchmarks run --datasets mnist emnist --methods fvhd umap opentsne \
  --out benchmarks/results/comparison.json --gallery benchmarks/results/fvhd-umap-tsne.png
```

| Flag | What it takes |
|---|---|
| `--methods` | `name` or `name:option=value,...`, with the options passed to the constructor: `fvhd`, `pca`, `umap`, `opentsne`, `pacmap`, `trimap` |
| `--device` | default `auto`; applies to FVHD only, and `fvhd:device=cpu` overrides it |
| `--datasets` | `mnist`, `fmnist`, `emnist` (the balanced split), `digits`, `grid` (a flat 100 × 100 grid), `torus` (10,000 points on its surface), or `npz:<path>` for a file with an `X` array and an optional integer `y` |
| `--max-samples`, `--pca` | data is shuffled, limited to 60,000 points and reduced to 50 dimensions by default |
| `--download`, `--data-root` | fetch the image datasets, or point at a folder that has them |
| `--seeds` | runs per method, 5 by default, written to a `.json` file and a `.md` table |
| `--plots <folder>` | the first seed's embeddings one class per panel, Shepard diagrams and the R_NX / G_NN curves |
| `--gallery <file.png>` | all methods side by side |

### Comparing a change with the baseline

Run the same datasets and methods, and report both files:

```bash
uv run python -m benchmarks run --datasets mnist emnist grid torus digits --methods fvhd pca \
  --out benchmark-results/my-change.json
uv run python -m benchmarks report benchmarks/results/d0f452f.json benchmark-results/my-change.json
```

> [!IMPORTANT]
> Use the same device for both, and look at the spread: differences smaller than about one standard deviation are noise. Quality does not need a fast machine, but timings are only comparable on the same one.

## Timing epochs

```bash
uv run python -m benchmarks speed --device mps --points 60000 1000000 --out benchmark-results/speed.json
```

This fits random graphs (`nn=8`, 16 random features) and prints one row per size and `--compile` setting (`off`, `on` or both):

| Column | Meaning |
|---|---|
| `Setup [s]` | a 2-epoch fit without compiling: mostly the PCA start and the random-pair targets |
| `Compile [s]` | how much longer the same fit takes compiled, after a small compiled fit has loaded the compiler. For the Metal kernel this is building its edge lists. With `torch.compile`, sizes in PyTorch's on-disk cache of compiled kernels take almost nothing |
| `Main [ms]`, `Late [ms]` | milliseconds per epoch of each phase, from the difference between fits of 100 and 600 epochs, median over `--repeats` |
| `Peak [MiB]` | the most device memory held during a 30-epoch fit with both phases. On CUDA it comes from `torch.cuda.max_memory_allocated`. On MPS it is read after every operation, which also sees the Metal kernel's buffers |

FVHD options go after `--options`, for example `--options rn_targets=unit`. Random graphs have no locality, so they show the slowest case; real graphs gain from the [point order](Performance#point-order).

## Metrics

All are "higher is better".

| Column | Meaning |
|---|---|
| `cf2`, `cf10`, `cf100` | Share of the k nearest embedded neighbours with the same class (ICCS 2020, Eq. 8). `cf`, the mean over k = 1–100, is in the JSON only |
| `Q_NX(15)` | Share of the 15 nearest original neighbours kept in the embedding |
| `AUC R_NX` | Neighbourhood agreement above chance, over all k with weight 1/k. 0 = random, 1 = perfect |
| `AUC G_NN` | Class purity gained (+) or lost (−) compared with the original space, same weighting |
| `trust15`, `cont15` | Trustworthiness and continuity |
| `triplet` | Share of random triplets whose distance order is kept: global structure. 0.5 = random |
| `spearman` | Rank correlation of random pair distances (the Shepard diagram) |

<details>
<summary><b>How the rank metrics are computed</b></summary>

- **Anchors:** the rank-based metrics (`Q_NX` to `cont15`) use 1,000 random query points (`--anchors`), each ranked against the whole dataset.
- **Why not a subsample:** ranking only within a subsample is cheaper, but it changes what "k neighbours" means and gives higher `AUC R_NX` values. The numbers quoted in the first GitHub issues were computed that way, so do not compare them with these.
- **Ties:** distance ties are broken by point index, as in the co-ranking matrix. Datasets are shuffled, so that this cannot favour collapsed embeddings of class-sorted data.

</details>

<details>
<summary><b>How times are measured</b></summary>

- **Medians** over the seeds, so they leave out the just-in-time compilation in the first run of some methods.
- **Columns:** `graph [s]` is the neighbour graph and `embed [s]` the rest. A dash means the method does not report its graph separately, so `embed [s]` includes it.
- **FVHD** builds its graph once per dataset and `nn`, and reuses it for all seeds.
- **References** run on the CPU with their default settings.
  - UMAP is unseeded, because a fixed seed would limit it to one thread.
  - TriMap gets an exact scikit-learn graph, because its own search with `annoy` returned a single neighbour per query when built from source on Apple silicon.

</details>

## Committed results

| File | Contents |
|---|---|
| [`comparison`](https://github.com/langMonk/FVHD/blob/main/benchmarks/results/comparison.md), [`comparison-cpu`](https://github.com/langMonk/FVHD/blob/main/benchmarks/results/comparison-cpu.md) | FVHD on MPS and on the CPU, UMAP and openTSNE, on MNIST and EMNIST. FVHD on MPS at `6c61189`, the rest at `d0f452f` |
| [`emnist-byclass`](https://github.com/langMonk/FVHD/blob/main/benchmarks/results/emnist-byclass.md), [`emnist-byclass-cpu`](https://github.com/langMonk/FVHD/blob/main/benchmarks/results/emnist-byclass-cpu.md) | The same methods on all 814,255 images of EMNIST ByClass, one seed |
| [`d0f452f`](https://github.com/langMonk/FVHD/blob/main/benchmarks/results/d0f452f.md) | **The FVHD baseline:** the defaults, unit targets, the Cauchy kernel, no late phase, no `spread` and `rank_decay=0.5`, plus PCA, on MNIST, EMNIST, the grid, the torus and the digits |
| [`6c61189`](https://github.com/langMonk/FVHD/blob/main/benchmarks/results/6c61189.md) | The defaults with the Metal kernel on MPS, on MNIST, EMNIST, the digits, the grid and the torus |
| [`d490bb6`](https://github.com/langMonk/FVHD/blob/main/benchmarks/results/d490bb6.md), [`5cf4bd6`](https://github.com/langMonk/FVHD/blob/main/benchmarks/results/5cf4bd6.md), [`1764c44`](https://github.com/langMonk/FVHD/blob/main/benchmarks/results/1764c44.md) | The same methods at earlier commits |
| [`f01872e`](https://github.com/langMonk/FVHD/blob/main/benchmarks/results/f01872e.md) | FVHD with the defaults of `f01872e`, plus PCA |
| [`v0.2.0`](https://github.com/langMonk/FVHD/blob/main/benchmarks/results/v0.2.0.md) | FVHD 0.2.0 without the late phase, with 100 late epochs (as in its `main.py`) and with its defaults, plus PCA |
| [`epochs`](https://github.com/langMonk/FVHD/blob/main/benchmarks/results/epochs.md), [`epochs-byclass`](https://github.com/langMonk/FVHD/blob/main/benchmarks/results/epochs-byclass.md) | FVHD from 500 to 2000 epochs, on the five datasets and on EMNIST ByClass; see [Choosing `epochs`](Parameters#choosing-epochs) |
| [`references`](https://github.com/langMonk/FVHD/blob/main/benchmarks/results/references.md) | UMAP, openTSNE, PaCMAP and TriMap on MNIST, EMNIST, the grid and the torus |

### Reproducing them

**`d0f452f`** (about 5 minutes on Apple silicon):

```bash
uv run python -m benchmarks run --datasets mnist emnist grid torus digits \
  --methods fvhd "fvhd:rn_targets=unit" "fvhd:kernel=cauchy" "fvhd:mutual_neighbors_epochs=None" \
  "fvhd:spread=None" "fvhd:rank_decay=0.5" pca \
  --out benchmarks/results/d0f452f.json
```

**`emnist-byclass`** has no loader of its own. It holds the training and test images of the ByClass split:
1. Scale them to [0, 1] and reduce them with `PCA(n_components=50, random_state=0)`.
2. Save them as `X` (float32) and `y` in an `.npz` file.
3. Run with `--datasets npz:emnist-byclass.npz --max-samples 1000000 --seeds 1`.

**`v0.2.0`** comes from the harness at commit `65e16cb`, which added it to the v0.2.0 code. Check that commit out in a separate worktree and run `uv run python -m benchmarks run`.

**Other datasets:** smallNORB and RCV-Reuters from the papers have no loader yet. Convert them to `.npz` and use `npz:<path>`.
