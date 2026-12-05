# Neighbour graphs

> [!TIP]
> **In short:** FVHD finds the graph itself, exactly up to 100,000 points and approximately above that. Approximate graphs cost almost nothing in quality. You can also pass a graph, save it to a file, and fit without `X` at all.

## Search

```mermaid
flowchart LR
    A{"knn_backend"} -->|exact| E["scikit-learn<br/>exact"]
    A -->|nndescent| N["PyNNDescent<br/>approximate"]
    A -->|auto, the default| B{"over 100,000<br/>points?"}
    B -->|no| E
    B -->|yes| C{"fast extra installed<br/>and metric supported?"}
    C -->|yes| N
    C -->|no| W["exact, with a warning"]
```

PyNNDescent details:
- **Neighbours:** it searches at least 30, since fewer lower its recall. Rows it leaves short are searched exactly.
- **Repeatability:** with an integer `random_state` its graph repeats.
- **First use:** it compiles its code, which then stays cached on disk.

### How exact does the graph need to be?

Not very. On EMNIST ByClass (814,255 images, 50 dimensions):

| | Exact | Approximate |
|---|---|---|
| Time | 158 s | **5.5 s** |
| Recall of the 8 / 32 nearest | 100% | 99.9% / 99.8% |
| `cf10` of the embedding | 0.723 | 0.723 |

To see how much recall can drop, a share of each point's 32 exact neighbours was replaced by random points (60,000 points, 3 seeds):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/wiki/langMonk/FVHD/images/recall-dark.png">
  <img alt="cf10 change against recall: at 0.95 recall MNIST loses 0.002 and EMNIST 0.007; at 0.80 they lose 0.015 and 0.030" src="https://raw.githubusercontent.com/wiki/langMonk/FVHD/images/recall-light.png">
</picture>

<details>
<summary>The numbers</summary>

| Recall | 1.00 | 0.99 | 0.95 | 0.90 | 0.80 |
|---|---|---|---|---|---|
| MNIST `cf10` | 0.964 | 0.964 | 0.962 | 0.959 | 0.949 |
| EMNIST `cf10` | 0.672 | 0.671 | 0.665 | 0.659 | 0.642 |

Replacing them by the next nearest points instead gave the same within 0.007.

</details>

### Making the search cheaper

**Reduce the dimensions first.** The search costs most in many dimensions:

```python
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline

embedding = make_pipeline(PCA(50), FVHD()).fit_transform(X)
```

**Cache it between fits.** Pass `memory`, a folder or a `joblib.Memory`, as in scikit-learn's pipelines. The cache is keyed on the data and on the search settings.

## Precomputed graphs

`fit_transform` takes a graph instead of searching, either as a `Graph` or as an integer array `nn_idx` of shape `(N, k)`.

- **No self edges:** graphs never include the point itself. Self entries are removed.
- **Size:** every point needs at least `nn` other neighbours. For the full [late-phase](Late-phase#late-phase) filter a graph needs `nn * mutual_helper_factor` columns, 32 with the defaults.

```python
import pandas as pd
from fvhd.knn import Graph, NeighborConfig, NeighborGenerator

generator = NeighborGenerator(df=pd.DataFrame(X), config=NeighborConfig(metric="euclidean"))
graph, mutual = generator.run(nn=32)
embedding = FVHD().fit_transform(X, graph=graph)
```

### Save and reload

```python
generator.save_binary("graph.bin")

graph = Graph()
graph.load_binary("graph.bin", nn_count=32)
```

- `nn_count` may be smaller than the number of stored neighbours; then the nearest ones are loaded.
- Files that are truncated, or have rows of different lengths, are rejected.

### Fit without the data

The graph is enough to fit, so `X` never has to fit in memory, as long as the start and the random pairs do not need it:

```python
embedding = FVHD(init="random", rn_targets="unit").fit_transform(None, graph=graph)
```

`kernel="cauchy"` works without `X` too.

## File format

The layout is the one [viskit](https://github.com/langMonk/viskit) loads, with little-endian values and no padding:

| Part | Content |
|---|---|
| Header | ASCII text `<points>;<neighbours per point>;8`, then a newline |
| Magic number | `0x01020304` as a 64-bit integer |
| Edges | For each point in order, for each neighbour from nearest to farthest: its index (int64) and distance (float32) |
