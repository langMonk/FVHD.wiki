# FVHD wiki

The [README](https://github.com/langMonk/FVHD) covers installation, basic use and the comparison with UMAP and t-SNE. These pages hold the rest:

- [Parameters](Parameters): every option and its default, reproducibility, starting from an earlier embedding
- [Method](Method): the forces and the late phase, and the evidence behind each default and option
- [Neighbour graphs](Neighbour-graphs): exact and approximate search, caching, precomputed graphs and their file format
- [Performance](Performance): devices, compiled steps, point order, speed and memory
- [Benchmarks](Benchmarks): the benchmark harness, its metrics and the committed results

Numbers come from `python -m benchmarks` on an Apple M4 Max unless stated otherwise. Scores are means over 3 or 5 seeds; [Metrics](Benchmarks#metrics) says what each one measures.
