# Performance

> [!TIP]
> **In short:** use `device="auto"`. It picks the GPU when the fit is large enough to repay compiling, and the parallel CPU kernel otherwise. An epoch of 1,000,000 points takes 1.7 ms on MPS and 6.5 ms on the CPU. 10,000,000 points fit on one GPU.

After the neighbour search the fit runs on `device`.
- **Copied there:** only the graph, the start and the random pairs, not `X`.
- **Read back:** nothing until the end, except the stress that `verbose` prints every 100 epochs.

## Choosing a device

| Hardware | Size of the fit, points × epochs | `device="auto"` picks |
|---|---|---|
| CUDA GPU | any | `"cuda"` |
| Apple silicon GPU | at least 8 × 10⁸, or 10⁷ without the `fast` extra | `"mps"` |
| anything else, or a smaller fit | | `"cpu"` |

- **Threshold:** 8 × 10⁸ is, for example, 400,000 points over 2,000 epochs. There the GPU repays the time it takes to compile. Without the `fast` extra the CPU is slower, so MPS takes over from 10⁷.
- **Record:** the fitted `device_` holds the choice.
- **Default:** `device` stays `"cpu"`, where the same `random_state` gives the same embedding.

## Speed

Milliseconds per epoch on an Apple M4 Max with the defaults, from `python -m benchmarks speed`:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/wiki/langMonk/FVHD/images/speed-dark.png">
  <img alt="Milliseconds per epoch for v0.2.0, compile=False and compile=True on MPS and CPU at 60k, 1M and 10M points" src="https://raw.githubusercontent.com/wiki/langMonk/FVHD/images/speed-light.png">
</picture>

<details>
<summary>The numbers</summary>

| Device | Points | v0.2.0 | `compile=False` | `compile=True` |
|---|---|---|---|---|
| `mps` | 60,000 | 1.54 | 0.67 | 0.097 |
| `mps` | 1,000,000 | 20.7 | 5.7 | 1.74 |
| `mps` | 10,000,000 | – | 108 | 76 |
| `cpu` | 60,000 | 3.45 | 2.31 | 0.38 |
| `cpu` | 1,000,000 | 30.2 | 20.2 | 6.5 |

</details>

- **Random graphs:** the benchmark's graphs have no locality, so the [point order](#point-order) cannot help them. Real graphs are faster.
- **CPU, 8 threads:** the Numba kernel takes 0.45 and 7.9 ms, against 2.87 and 32.7 ms for v0.2.0 on 8 threads.
- **Late phase:** compiled epochs take about a quarter longer on MPS and 15% longer on the CPU.
- **Other options:** `rn_targets="unit"` and `kernel="cauchy"` pick their shifted pairs inside the compiled step, so they take as long as the defaults.
- **[`spread`](Late-phase#spread):** it recomputes its density every 4 late epochs, which takes 0.30 ms on MPS and 0.39 ms on the CPU for 60,000 points. It reads the density at every point in every late epoch, inside the compiled step. On MNIST it adds about 3% to the fit (graph and embedding) on either device.

## CPU

With the `fast` extra the CPU runs a parallel Numba kernel.

| | |
|---|---|
| How it is parallel | each thread computes the forces on its own points, from a list of the edges each point takes part in. No two threads write to the same point, so any number of threads gives the same embedding |
| When `compile=None` uses it | from 10⁷ points × epochs, such as 5,000 points over 2,000 epochs, where it overtakes PyTorch |
| Dimensions | 2 or 3; other `n_components` use PyTorch |
| First use | compiles in about 1.3 s after installing; later processes load it from a cache |

> [!NOTE]
> On Apple silicon `n_jobs=-1` uses only the performance cores. Every epoch waits for its slowest thread. With the efficiency cores too, an epoch of 1,000,000 points took 7.5 ms instead of 6.4 ms.

## GPU

`compile` fuses each epoch into a few GPU kernels with `torch.compile`.

| | |
|---|---|
| First fit in a process | about 1.7 s to compile, mostly importing the compiler |
| Each new data size or setting | about 0.6 s more; PyTorch keeps compiled kernels in a cache on disk |
| When `compile=None` uses it on `"mps"` | from 3 × 10⁸ points × epochs (such as 150,000 points over 2,000 epochs), or from 10⁸ once the compiler is loaded (importing `torchvision` loads it, for example) |
| On `"cuda"` | off by default, as it is untested |
| If compiling fails | the fit warns and runs without it |

Pass `compile=True` when fitting many times in one process, or with fewer `epochs`, which can fall below these sizes (see [Choosing `epochs`](Parameters#choosing-epochs)).

CUDA has not been measured, as no NVIDIA GPU was available. On one, this command reports epoch times and the peak memory from `torch.cuda.max_memory_allocated`:

```bash
uv run python -m benchmarks speed --device cuda --points 60000 1000000 10000000
```

## Point order

From 100,000 points the fit numbers the points by reverse Cuthill–McKee on the neighbour graph, so that neighbours sit close together in memory. It returns the embedding in the input order.

| Data | Order takes | Epoch before → after |
|---|---|---|
| EMNIST ByClass, 814,255 points, 50 dims | 0.2 s | compiled MPS: 1.33 → 0.80 ms; CPU: 7% shorter |
| 10,000,000 points in 100 clusters, 16 dims | about 3 s | compiled MPS: 80.8 → 19.5 ms |

On ByClass the whole embedding on MPS took 6.2 s instead of 6.9 s, with `cf10` 0.724 instead of 0.723.

## Memory

About **600 bytes per point** at the peak of a fit without compiling, which keeps more temporary tensors: 595 MiB on MPS for 1,000,000 points, and 5.4 GiB for 10,000,000.

| Part | Size |
|---|---|
| The 32 candidate random partners of each point and their target distances | 256 bytes per point; `rn_targets="unit"` does not need them |
| The averaged push of the late phase | 8 bytes per point in 2 dimensions |
| The grid of `spread` | at most 8.5 MB |

- **CUDA** holds the same tensors, so 10,000,000 points should fit on a 16 GB GPU.
- **Velocities** stay in float32. Float16 would save 4 bytes per point, and a compiled epoch of 1,000,000 points took 1.42 ms instead of 1.52, within the spread between runs.

## Testing devices

- **Quality, not coordinates:** on a GPU the forces on a point are added in a varying order. So a test compares devices by quality: on the digits, every device must reach the class purity and trustworthiness of the CPU within 0.01.
- **CI:** it runs on Ubuntu without a GPU, so the MPS and CUDA paths are tested only where one is present.

## Beyond one GPU

> [!NOTE]
> This is a design only.

At about 600 bytes per point, 100,000,000 points need about 60 GB.

```mermaid
flowchart LR
    subgraph G1["GPU 1"]
        B1["Block 1 of the point order<br/>positions, velocities"]
    end
    subgraph G2["GPU 2"]
        B2["Block 2"]
    end
    subgraph Gk["GPU k"]
        Bk["Block k"]
    end
    B1 <-->|"all-gather of positions, every epoch"| B2
    B2 <--> Bk
```

- **Split:** the points would be split into contiguous blocks of the point order, one per GPU.
- **Forces:** each GPU would keep the positions and velocities of its block. It would compute the forces on its own points in the pull form of the CPU kernel, so that no GPU writes to another's points.
- **Exchange:** each epoch the GPUs would exchange positions with an all-gather of 8 bytes per point in 2 dimensions. For 100,000,000 points that is 800 MB, a few milliseconds over NVLink.
- **Why every epoch:** the random pairs need it, the late phase included, since their partners can be anywhere.
