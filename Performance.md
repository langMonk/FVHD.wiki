# Performance

> [!TIP]
> **In short:** use `device="auto"`. It picks a CUDA GPU if there is one, then the Apple silicon GPU, whose [Metal kernel](#metal-kernel) beats the CPU from 1,000 points, and the parallel CPU kernel otherwise. An epoch of 1,000,000 points takes 0.9 ms on MPS and 6.5 ms on the CPU. 10,000,000 points fit on one GPU.

After the neighbour search the fit runs on `device`.
- **Copied there:** only the graph, the start and the random pairs, not `X`.
- **Read back:** nothing until the end, except the stress that `verbose` prints every 100 epochs.

## Choosing a device

| Hardware | Size of the fit, points × epochs | `device="auto"` picks |
|---|---|---|
| CUDA GPU | any | `"cuda"` |
| Apple silicon GPU | any, in 2 or 3 dimensions; otherwise at least 8 × 10⁸, or 10⁷ without the `fast` extra | `"mps"` |
| anything else, or a smaller fit | | `"cpu"` |

- **Any size:** in 2 or 3 dimensions MPS runs the [Metal kernel](#metal-kernel), which needs no compiling. With the graph given, it fit 1,000 points in 0.10 s against 0.27 s on the CPU, and 60,000 points in 0.23 s against 1.06 s, even counting the first fit of a process.
- **Threshold:** with other `n_components`, or `compile=False`, MPS takes over from 8 × 10⁸ points × epochs, such as 400,000 points over 2,000 epochs, where `torch.compile` repays its time. Without the `fast` extra the CPU is slower, so MPS takes over from 10⁷.
- **Record:** the fitted `device_` holds the choice.
- **Default:** `device` stays `"cpu"`. The same `random_state` repeats the embedding on the CPU and with the Metal kernel, but the two give different embeddings.

## Speed

Milliseconds per epoch on an Apple M4 Max with the defaults, from `python -m benchmarks speed`:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/wiki/langMonk/FVHD/images/speed-dark.png">
  <img alt="Milliseconds per epoch for v0.2.0, compile=False, torch.compile and compile=True on MPS and CPU at 60k, 1M and 10M points" src="https://raw.githubusercontent.com/wiki/langMonk/FVHD/images/speed-light.png">
</picture>

<details>
<summary>The numbers</summary>

| Device | Points | v0.2.0 | `compile=False` | `torch.compile`, 0.3.0 | `compile=True` |
|---|---|---|---|---|---|
| `mps` | 60,000 | 1.54 | 0.67 | 0.096 | 0.062 |
| `mps` | 1,000,000 | 20.7 | 5.7 | 1.81 | 0.91 |
| `mps` | 10,000,000 | – | 108 | 74 | 38 |
| `cpu` | 60,000 | 3.45 | 2.31 | – | 0.38 |
| `cpu` | 1,000,000 | 30.2 | 20.2 | – | 6.5 |

`compile=True` is the Metal kernel on MPS and the Numba kernel on the CPU.

</details>

- **Random graphs:** the benchmark's graphs have no locality, so the [point order](#point-order) cannot help them. Real graphs are faster.
- **CPU, 8 threads:** the Numba kernel takes 0.45 and 7.9 ms, against 2.87 and 32.7 ms for v0.2.0 on 8 threads.
- **Late phase:** Metal epochs take 0.083, 1.0 and 39 ms, 1–35% longer than in the main phase; with `torch.compile` they took 0.22, 3.5 and 103 ms. On the CPU they take 15% longer.
- **Other options:** `rn_targets="unit"` and `kernel="cauchy"` pick their shifted pairs inside the compiled step, so they take as long as the defaults.
- **[`spread`](Late-phase#spread):** it recomputes its density every 4 late epochs, which takes 0.13 ms on MPS and 0.39 ms on the CPU for 60,000 points. It reads the density at every point in every late epoch, inside the compiled step. On MNIST it adds under 1% to the fit (graph and embedding) on MPS, and about 3% on the CPU.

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

### Metal kernel

On MPS, in 2 or 3 dimensions, `compile=None` and `compile=True` run each epoch as one Metal kernel, built with `torch.mps.compile_shader`.

| | |
|---|---|
| How it is parallel | as on the CPU: one GPU thread per point adds up the forces from every edge the point takes part in, from both ends. No point is written by two threads |
| Repeatability | the sums run in a fixed order, and `spread` adds up its density in 64-bit integers, so the same `random_state` gives the same embedding on every run |
| First fit in a process | about 0.1 s longer than later fits. MNIST, graph included, takes 1.1 s in a fresh process, against 2.4 s before the kernel |
| Setup | lists of each point's reverse edges and random partners, built on the GPU: 0.9 s for 10,000,000 points |
| If it fails | the fit warns and runs the plain PyTorch step |

`compile=False` runs the plain PyTorch step.

### `torch.compile`

With other `n_components`, in PyTorch releases without `torch.mps.compile_shader`, and with `compile=True` on CUDA, `torch.compile` fuses each epoch into a few GPU kernels.

| | |
|---|---|
| First fit in a process | about 1.7 s to compile, mostly importing the compiler |
| Each new data size or setting | about 0.6 s more; PyTorch keeps compiled kernels in a cache on disk |
| When `compile=None` uses it on `"mps"` | from 3 × 10⁸ points × epochs (such as 150,000 points over 2,000 epochs), or from 10⁸ once the compiler is loaded (importing `torchvision` loads it, for example) |
| On `"cuda"` | off by default, as it is untested |
| If compiling fails | the fit warns and runs without it |

Pass `compile=True` when fitting many times in one process, or with fewer `epochs`, which can fall below these sizes.

CUDA has not been measured, as no NVIDIA GPU was available. On one, this command reports epoch times and the peak memory from `torch.cuda.max_memory_allocated`:

```bash
uv run python -m benchmarks speed --device cuda --points 60000 1000000 10000000
```

## Point order

From 100,000 points the fit numbers the points by reverse Cuthill–McKee on the neighbour graph, so that neighbours sit close together in memory. It returns the embedding in the input order.

| Data | Order takes | Epoch before → after |
|---|---|---|
| EMNIST ByClass, 814,255 points, 50 dims | 0.2 s | `torch.compile` on MPS: 1.33 → 0.80 ms; CPU: 7% shorter |
| 10,000,000 points in 100 clusters, 16 dims | about 3 s | `torch.compile` on MPS: 80.8 → 19.5 ms |

On ByClass the whole embedding on MPS took 6.2 s instead of 6.9 s, with `cf10` 0.724 instead of 0.723.

## Memory

At the peak of a fit on MPS:

| Step | 1,000,000 points | 10,000,000 points |
|---|---|---|
| `compile=False` | 595 MiB | 5.4 GiB |
| The Metal kernel | 1.1 GiB | 8.8 GiB |

| Part | Size |
|---|---|
| The 32 candidate random partners of each point and their target distances | 256 bytes per point; `rn_targets="unit"` does not need them |
| The averaged push of the late phase | 8 bytes per point in 2 dimensions |
| The grid of `spread` | at most 8.5 MB |
| The Metal kernel's lists of random partners that point back at each point | 256 bytes per point |
| Its lists of reverse edges, for the graph and the late graph | 36 bytes per point each |

- **CUDA** holds the same tensors, so 10,000,000 points should fit on a 16 GB GPU.
- **Velocities** stay in float32. Float16 would save 4 bytes per point, and a compiled epoch of 1,000,000 points took 1.42 ms instead of 1.52, within the spread between runs.

## Testing devices

- **Quality, not coordinates:** with `torch.compile` and on CUDA the forces on a point are added in a varying order. So a test compares devices by quality: on the digits, every device must reach the class purity and trustworthiness of the CPU within 0.01.
- **The Metal kernel:** tests check that it takes the same steps as PyTorch, to float32 rounding, for every combination of options, and that a seed repeats the embedding exactly.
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
