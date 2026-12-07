# FedHPC weighted-sum scheduling

The OptFrame example assigns each job to an eligible resource type and a
discrete start slot. It uses the built FedHPC instance's release and horizon
bounds, occupation times, monetary costs, node demands, and initial occupancy.
Cloud types have unlimited capacity and may finish after the planning horizon
when their feasible start window permits it. Fixed type charges, if present,
are paid once per type used.

The two lexicographic optima give the fastest schedule `(f1_T, f2_T)` and the
cheapest schedule `(f1_0, f2_0)`. For weight `alpha` on turnaround, the search
minimizes

```text
alpha * (f1 - f1_T) / (f1_0 - f1_T)
  + (1 - alpha) * (f2 - f2_0) / (f2_T - f2_0)
```

with `f1 <= f1_0` and `f2 <= f2_T`. Here `f1` sums weighted turnaround and
`f2` sums costs. Standard FedHPC jobs have unit weight. The evaluator checks
turnaround and cost bounds using integer completion levels and cost units.
The fixed release-time offset cancels from the normalized turnaround term.
If the ranges collapse, the shared optimum is returned with score zero.

A genome stores a job order and placement options. The decoder schedules each
job at the earliest feasible start for its chosen type, taking into account
every slot it occupies. Search moves swap jobs in the order or change one
placement. Both methods start from whichever exact reference schedule scores
better. The `anchor` baseline returns that starting schedule.

- `sa` uses OptFrame's `BasicSA` with initial temperature 0.05 and geometric
  cooling by 0.9 after each block of `floor(budget / 70) + 1` moves.
- `ils` uses `ILSL` with sampled first-improvement descent. Descent stops after
  64 misses in a row. The perturbation increases from 2 moves after every five
  unsuccessful cycles, up to 16 moves.

## Build and verify

Run from the OptFrame checkout with a C++20 compiler, CMake, and Python 3.

```sh
cmake -S Examples/FedHPC -B build/fedhpc -DCMAKE_BUILD_TYPE=Release
cmake --build build/fedhpc
ctest --test-dir build/fedhpc --output-on-failure
```

The benchmark driver requires the existing `fedhpc` Python package and Gurobi.
Pass it one or more JSON files readable by `fedhpc.data.Instance.from_file`.
For a built or adjusted instance in Python, `encode` accepts the instance and
its two exact reference schedules directly.

```sh
python Examples/FedHPC/benchmark.py build/fedhpc/fedhpc-optframe \
  /path/to/fedhpc/data/generated/A_fedhpc_n100_lE_iM.json \
  /path/to/fedhpc/data/generated/A_fedhpc_n100_lF_iM.json \
  --output /tmp/fedhpc-optframe.jsonl
```

The defaults compare alpha values 0.25, 0.5 and 0.75 with seeds 42, 43 and 44
and a shared limit of 10,000 search evaluations per run. The driver uses an
unreduced space-time formulation for the exact solves and requires certified
reference points and weighted optima. It validates all schedules and
recomputes their objectives with FedHPC. JSONL rows include both objectives,
the weighted score, the exact optimum, the gap, and timings. Pass
`--schedules` to include job assignments. Search timings exclude input
parsing, process startup, and the shared exact reference solves. Reference and
weighted-optimum wall times include Gurobi model construction and optimization.

## Benchmark results

Both generated instances in the command above contain 964 jobs. The table
shows the median relative gap to the exact weighted optimum across the three
seeds. The better reference schedule is deterministic.

| Initial on-premises load | Alpha | Better reference | Simulated annealing | Iterated local search |
| --- | ---: | ---: | ---: | ---: |
| Full (`lE`) | 0.25 | 25.19% | 25.13% | 6.14% |
| Full (`lE`) | 0.50 | 142.04% | 34.79% | 7.96% |
| Full (`lE`) | 0.75 | 67.97% | 39.25% | 2.90% |
| Free (`lF`) | 0.25 | 1.22% | 1.22% | 1.22% |
| Free (`lF`) | 0.50 | 41.34% | 30.23% | 11.70% |
| Free (`lF`) | 0.75 | 9.72% | 9.72% | 3.82% |

Across the 18 runs per search method, simulated annealing had a 26.76% median
gap and took 0.121 s per run at the median. Iterated local search had a 4.76%
median gap and took 0.110 s. The shared exact references took 24–26 s per
instance. Each exact weighted solve took 14–22 s. All 42 returned assignments
passed FedHPC's feasibility and objective checks. These measurements used
Gurobi 13.0.2 with four threads and FedHPC revision `633c02f1`.
