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
every slot it occupies. The local searches swap jobs in the order or change
one placement. When solving the references from scratch, all methods start
from whichever exact reference schedule scores better. The `anchor` baseline
returns the starting schedule.

- `sa` uses OptFrame's `BasicSA` with initial temperature 0.05 and geometric
  cooling by 0.9 after each block of `floor(budget / 70) + 1` moves.
- `ils` uses `ILSL` with sampled first-improvement descent. Descent stops after
  64 misses in a row. The perturbation increases from 2 moves after every five
  unsuccessful cycles, up to 16 moves.
- `tabu` samples 16 moves per step and accepts the best admissible candidate.
  It forbids the reverse of each of the last seven moves unless that move
  improves the best score seen so far.
- `brkga` uses OptFrame's biased random-key genetic algorithm. Two keys per
  job encode its priority and placement option. The population has 50
  individuals, 20% elites, 20% random immigrants and 70% inheritance from the
  elite parent per key. The initial population contains the starting
  schedule and copies with each key randomized independently at 2%.
- `lahc` uses late-acceptance hill climbing. A move may match or improve
  the current score or the score stored 64 steps earlier.
- `vns` uses variable-neighborhood search. It shakes the best solution
  with one job insertion, four mixed moves, or eight mixed moves, then
  applies sampled first-improvement descent with a 32-miss limit. An
  improvement resets the shake to the first neighborhood.
- `grasp` uses greedy randomized construction followed by sampled descent.
  Each restart draws the next job from the first four remaining jobs in
  the seed order and places it from a restricted list of feasible options.
  The list contains placements within 8% of the range of their incremental
  scores from the lowest score. Each construction blends the target alpha
  with a fresh uniform draw. Descent evaluates the resulting schedule with
  the target alpha.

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
`--schedules` to include job assignments or `--methods` to select specific
methods. Search timings exclude input
parsing, process startup, and the shared exact reference solves. Reference and
weighted-optimum wall times include Gurobi model construction and optimization.

## Generated workload suite

The benchmark accepts an entire instance directory and skips its manifest.
The generated workload suite can reuse reference values and weighted
solutions from the existing FedHPC archive. The archive identifies instances
by filename and job count. Use the instance files that produced that archive.

```sh
python Examples/FedHPC/benchmark.py build/fedhpc/fedhpc-optframe \
  /path/to/fedhpc/data/generated \
  --history /path/to/fedhpc/results/generated_bench/bench_io_noreduc.jsonl \
  --workers 8 --threads 1 --output /tmp/fedhpc-optframe-generated.jsonl
```

All methods share one starting schedule per instance in archive mode. The
driver chooses a feasible FedHPC baseline inside the archived bounds with the
lowest score at alpha 0.5. If the simple baselines cannot provide one, the
driver tries FedHPC dispatch at alpha 0.5, 0.25 and 0.75, then falls back to a
reduced space-time solve. The `anchor` row reports that shared starting
schedule. Seed construction time is recorded separately.

The driver records a relative optimality gap only when the archive certifies
both reference points and the weighted optimum, and the optimum is positive.
Other rows retain the score and the comparison value, with certification
recorded explicitly. A zero-range instance yields score zero without search.
Timing with multiple workers measures elapsed time under concurrent load.

All 108 instances (964 or 3,340 jobs each) matched the workload manifest and
produced 7,128 schedules that passed validation. The 324 instance–alpha
cases included 236 with a certified positive optimum, 63 with a zero
optimum, and 25 with an uncertified reference or weighted optimum. The table
uses the 236 cases with a certified positive optimum and all three seeds
for each search. Median search time excludes the shared starting schedule,
which took 1.813 s at the median on those cases.

| Method | Median gap to optimum | Median search time | Cases with best median score, ties included |
| --- | ---: | ---: | ---: |
| Starting schedule | 53.83% | — | — |
| Tabu search | 18.84% | 0.555 s | 116 |
| Iterated local search | 19.78% | 0.615 s | 39 |
| Variable-neighborhood search | 20.99% | 0.610 s | 23 |
| GRASP | 21.34% | 0.754 s | 69 |
| Late-acceptance hill climbing | 40.35% | 0.720 s | 34 |
| BRKGA | 40.40% | 3.613 s | 11 |
| Simulated annealing | 44.06% | 0.822 s | 11 |

The [per-instance results](generated-results.csv) include the comparison
status and median scores, gaps, and times for every alpha. This run used
FedHPC revision `633c02f1` and archive SHA-256
`d00815f3a597eed67ae9ad78ab362c3ed94a08e68cd1cdc6d35fb09e6c190067`.

## Initial four-method benchmark with fresh exact solves

Both generated instances in the fresh-solve command contain 964 jobs. The table
shows the median relative gap to the exact weighted optimum across the three
seeds. The better reference schedule is deterministic.

| Initial on-premises load | Alpha | Better reference | Simulated annealing | Iterated local search | Tabu search | BRKGA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full (`lE`) | 0.25 | 25.18% | 25.13% | 6.14% | 5.99% | 18.92% |
| Full (`lE`) | 0.50 | 142.04% | 34.79% | 7.96% | 8.83% | 28.60% |
| Full (`lE`) | 0.75 | 67.97% | 39.25% | 2.90% | 3.16% | 16.59% |
| Free (`lF`) | 0.25 | 1.22% | 1.22% | 1.22% | 1.16% | 1.22% |
| Free (`lF`) | 0.50 | 41.34% | 30.23% | 11.70% | 7.87% | 24.87% |
| Free (`lF`) | 0.75 | 9.72% | 9.72% | 3.82% | 2.41% | 5.67% |

The medians below use all 18 runs per method.

| Method | Median gap | Median search time |
| --- | ---: | ---: |
| Simulated annealing | 26.76% | 0.122 s |
| Iterated local search | 4.76% | 0.113 s |
| Tabu search | 4.84% | 0.114 s |
| BRKGA | 18.02% | 0.666 s |

The shared exact references took 23.8–26.4 s per instance.
Each exact weighted solve took 13.7–21.7 s.
All 78 returned assignments passed FedHPC’s feasibility and objective
checks. These measurements used Gurobi 13.0.2 with four threads and FedHPC
revision `633c02f1`.
