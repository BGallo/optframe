# SPDX-License-Identifier: MIT
"""Benchmark OptFrame against the unreduced FedHPC space-time formulation."""

import argparse
import json
import math
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from fedhpc.data import Instance
from fedhpc.formulations import SpaceTimeFormulation
from fedhpc.model import solve_f1, solve_f2, solve_weighted_sum

METHODS = ("anchor", "sa", "ils", "tabu", "brkga", "lahc", "vns", "grasp")


@dataclass(frozen=True)
class Point:
    f1: float
    f2: float


def objective_levels(instance, assignment):
    instance.check_schedule(assignment)
    completion = {
        j: start + instance.p_occ[j, m] for j, (m, start) in assignment.items()
    }
    return instance.f1_of(completion), instance.f2_of(assignment)


def encode(instance, fast, cheap, initial_assignments=None):
    """Serialize a built Instance, objective bounds and two initial schedules."""
    types = instance.instance_types
    type_index = {m.id: i for i, m in enumerate(types)}
    lines = [[instance.horizon, len(types), len(instance.jobs)]]
    for m in types:
        fixed = instance.f2_units(m.fixed_cost)
        if m.capacity is None:
            lines.append([-1, fixed])
        else:
            free = [
                m.capacity - instance.occupied.get((m.id, t), 0)
                for t in range(instance.horizon)
            ]
            lines.append([m.capacity, fixed, *free])

    job_options = {}
    for job in instance.jobs:
        options = [m for m in instance.F[job.id] if instance.T[job.id, m]]
        job_options[job.id] = {m: i for i, m in enumerate(options)}
        lines.append([job.nodes, int(job.weight), len(options)])
        for m in options:
            key = job.id, m
            starts = instance.T[key]
            if starts.step != 1:
                raise ValueError(f"Noncontiguous start times for {key}")
            lines.append(
                [
                    type_index[m],
                    instance.p_occ[key],
                    starts.start,
                    starts.stop - 1,
                    instance.c_units[key],
                ]
            )

    lines.append(
        [
            instance.f1_level(fast.f1),
            instance.f2_units(fast.f2),
            instance.f1_level(cheap.f1),
            instance.f2_units(cheap.f2),
        ]
    )
    if initial_assignments is None:
        initial_assignments = fast.assignment, cheap.assignment
    for assignment in initial_assignments:
        instance.check_schedule(assignment)
        for job in instance.jobs:
            m, start = assignment[job.id]
            lines.append([job_options[job.id][m], start])
    return "".join(" ".join(map(str, line)) + "\n" for line in lines)


def weighted_score(alpha, f1, f2, fast, cheap):
    if not fast.f1 - 1e-8 <= f1 <= cheap.f1 + 1e-8:
        raise ValueError(f"Turnaround outside reference interval: {f1}")
    if not cheap.f2 - 1e-8 <= f2 <= fast.f2 + 1e-8:
        raise ValueError(f"Cost outside reference interval: {f2}")
    if cheap.f1 == fast.f1 or fast.f2 == cheap.f2:
        return 0.0
    return alpha * (f1 - fast.f1) / (cheap.f1 - fast.f1) + (1 - alpha) * (
        f2 - cheap.f2
    ) / (fast.f2 - cheap.f2)


def optframe_run(binary, instance, payload, method, alpha, seed, budget):
    output = subprocess.run(
        [str(binary), method, str(alpha), str(seed), str(budget)],
        input=payload,
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    ).stdout.splitlines()
    if len(output) != len(instance.jobs) + 1:
        raise ValueError("Unexpected number of rows in OptFrame output")
    score, evaluations, seconds = output[0].split()
    assignment = {}
    for job, line in zip(instance.jobs, output[1:], strict=True):
        index, start = map(int, line.split())
        if not 0 <= index < len(instance.instance_types):
            raise ValueError(f"Unknown resource index: {index}")
        assignment[job.id] = instance.instance_types[index].id, start
    return assignment, float(score), int(evaluations), float(seconds)


def fresh_reference(instance, args):
    formulation = SpaceTimeFormulation(
        collapse_unbounded=False,
        pareto_unbounded=False,
        rejection_deadlines=False,
        lex_deadlines=False,
    )
    params = {
        "OutputFlag": 0,
        "Threads": args.threads,
        "MIPGap": 0,
        "TimeLimit": args.time_limit,
    }
    start = perf_counter()
    fast = solve_f1(instance, formulation, **params)
    cheap = solve_f2(instance, formulation, **params)
    reference_seconds = perf_counter() - start
    if fast.status != "optimal" or cheap.status != "optimal":
        raise RuntimeError(
            f"Uncertified reference points: {fast.status}, {cheap.status}"
        )

    payload = encode(instance, fast, cheap)
    for alpha in args.alphas:
        start = perf_counter()
        if cheap.f1 == fast.f1 or fast.f2 == cheap.f2 or alpha == 1:
            exact = fast
        elif alpha == 0:
            exact = cheap
        else:
            exact = solve_weighted_sum(
                instance,
                alpha,
                fast.f1,
                fast.f2,
                cheap.f1,
                formulation,
                f2_0=cheap.f2,
                **params,
            )
        exact_seconds = perf_counter() - start
        if exact.status != "optimal":
            raise RuntimeError(
                f"Uncertified weighted optimum at alpha {alpha}: {exact.status}"
            )
        f1, f2 = objective_levels(instance, exact.assignment)
        optimum = weighted_score(alpha, f1, f2, fast, cheap)
        yield (
            alpha,
            fast,
            cheap,
            payload,
            optimum,
            True,
            reference_seconds,
            exact_seconds,
            None,
        )


def historical_seed(instance, fast, cheap, args):
    from fedhpc import baselines
    from fedhpc.moea import weighted_solve_dispatch

    def admissible(solution):
        return (
            len(solution.assignment) == len(instance.jobs)
            and fast.f1 - 1e-8 <= solution.f1 <= cheap.f1 + 1e-8
            and cheap.f2 - 1e-8 <= solution.f2 <= fast.f2 + 1e-8
        )

    greedy = baselines.greedy_earliest_completion(instance)
    if fast.f2 == cheap.f2 and admissible(greedy):
        return greedy
    choices = [greedy, baselines.onprem_only_spt(instance)]
    choices.extend(
        baselines.threshold_bursting(instance, threshold)
        for threshold in (0, 1, 2, 3, 6, 12, 24, 48, 96)
    )
    feasible = [sol for sol in choices if admissible(sol)]
    if feasible:
        return min(feasible, key=lambda s: weighted_score(0.5, s.f1, s.f2, fast, cheap))
    for alpha in (0.5, 0.25, 0.75):
        sol = weighted_solve_dispatch(
            instance,
            alpha,
            f1_T=fast.f1,
            f2_T=fast.f2,
            f1_0=cheap.f1,
            f2_0=cheap.f2,
            seed=42,
            n_threads=args.threads,
        )
        if admissible(sol):
            return sol
    sol = solve_weighted_sum(
        instance,
        0.5,
        fast.f1,
        fast.f2,
        cheap.f1,
        f2_0=cheap.f2,
        OutputFlag=0,
        Threads=args.threads,
        TimeLimit=args.time_limit,
    )
    if admissible(sol):
        return sol
    raise ValueError(
        "Could not construct a feasible schedule inside the historical bounds"
    )


def historical_reference(instance, args, history):
    fast_rec, cheap_rec = history["lex_f1"], history["lex_f2"]
    if fast_rec["status"] != "optimal":
        raise ValueError("Historical benchmark lacks a certified fastest reference")
    fast = Point(fast_rec["f1"], fast_rec["f2"])
    cheap = Point(cheap_rec["f1"], cheap_rec["f2"])
    start = perf_counter()
    initial = historical_seed(instance, fast, cheap, args)
    seed_seconds = perf_counter() - start
    payload = encode(instance, fast, cheap, (initial.assignment, initial.assignment))
    for alpha in args.alphas:
        exact = history["lams"][str(alpha)]["gurobi"]
        score = weighted_score(alpha, exact["f1"], exact["f2"], fast, cheap)
        certified = cheap_rec["status"] == exact["status"] == "optimal"
        yield alpha, fast, cheap, payload, score, certified, None, None, seed_seconds


def benchmark(instance, args, history=None):
    references = (
        fresh_reference(instance, args)
        if history is None
        else historical_reference(instance, args, history)
    )
    for (
        alpha,
        fast,
        cheap,
        payload,
        comparison,
        certified,
        ref_seconds,
        exact_seconds,
        seed_seconds,
    ) in references:
        for method in args.methods:
            seeds = args.seeds[:1] if method == "anchor" else args.seeds
            for seed in seeds:
                assignment, reported, evaluations, seconds = optframe_run(
                    args.binary, instance, payload, method, alpha, seed, args.budget
                )
                f1, f2 = objective_levels(instance, assignment)
                score = weighted_score(alpha, f1, f2, fast, cheap)
                if not math.isclose(score, reported, rel_tol=1e-8, abs_tol=1e-10):
                    raise ValueError(
                        f"Objective mismatch: OptFrame={reported}, FedHPC={score}"
                    )
                if certified and score < comparison - 1e-8:
                    raise ValueError(
                        f"OptFrame score {score} beats the certified optimum {comparison}"
                    )
                if not 0 <= evaluations <= args.budget:
                    raise ValueError(f"Invalid evaluation count: {evaluations}")
                gap = max(0.0, score - comparison) if certified else None
                row = {
                    "alpha": alpha,
                    "method": method,
                    "seed": seed,
                    "budget": args.budget,
                    "evaluations": evaluations,
                    "seconds": seconds,
                    "f1": f1,
                    "f2": f2,
                    "score": score,
                    "optimum": comparison if certified else None,
                    "comparison_score": comparison,
                    "comparison_certified": certified,
                    "absolute_gap": gap,
                    "gap_percent": 100 * gap / comparison
                    if certified and comparison > 1e-10
                    else None,
                    "reference_seconds": ref_seconds,
                    "seed_seconds": seed_seconds,
                    "exact_seconds": exact_seconds,
                    "fastest": [fast.f1, fast.f2],
                    "cheapest": [cheap.f1, cheap.f2],
                }
                if args.schedules:
                    row["assignment"] = assignment
                yield row


def run_instance(path, args, history):
    instance = Instance.from_file(path)
    if history is not None and history["n_jobs"] != len(instance.jobs):
        raise ValueError(f"Historical job count disagrees with {path.name}")
    return [
        {"instance": path.stem, "jobs": len(instance.jobs), **row}
        for row in benchmark(instance, args, history)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=lambda p: Path(p).resolve())
    parser.add_argument("instances", nargs="+", type=Path)
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.25, 0.5, 0.75])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--budget", type=int, default=10_000)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--time-limit", type=float, default=120)
    parser.add_argument("--schedules", action="store_true")
    parser.add_argument(
        "--history", type=Path, help="Existing FedHPC generated benchmark JSONL"
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        not all(0 <= a <= 1 for a in args.alphas)
        or not all(0 <= s < 2**32 for s in args.seeds)
        or not 0 < args.budget < 2**31
        or args.threads < 1
        or args.workers < 1
        or not math.isfinite(args.time_limit)
        or args.time_limit <= 0
    ):
        parser.error("Invalid alpha, seed, budget, thread count or time limit")

    paths = sorted(
        {
            path
            for entry in args.instances
            for path in (entry.glob("*.json") if entry.is_dir() else [entry])
            if path.name != "manifest.json"
        }
    )
    if not paths:
        parser.error("No instance files found")
    history = None
    if args.history:
        with args.history.open() as source:
            history = {row["name"]: row for row in map(json.loads, source)}
        for path in paths:
            record = history.get(path.stem)
            if not record or any(
                str(alpha) not in record["lams"] for alpha in args.alphas
            ):
                parser.error(
                    f"Missing historical results for {path.stem} and requested alpha values"
                )

    def record_result(output, path, rows):
        output.write("".join(json.dumps(row) + "\n" for row in rows))
        output.flush()
        print(f"{path.stem}: {len(rows)} schedules validated", flush=True)

    failures = []
    with args.output.open("w") as output:
        if args.workers == 1:
            for path in paths:
                rows = run_instance(path, args, history[path.stem] if history else None)
                record_result(output, path, rows)
        else:
            with ProcessPoolExecutor(args.workers) as pool:
                pending = {
                    pool.submit(
                        run_instance,
                        path,
                        args,
                        history[path.stem] if history else None,
                    ): path
                    for path in paths
                }
                for task in as_completed(pending):
                    path = pending[task]
                    try:
                        rows = task.result()
                    except Exception as error:  # noqa: BLE001 - report per-instance failures
                        failures.append(path.stem)
                        print(f"{path.stem}: {error}", file=sys.stderr, flush=True)
                    else:
                        record_result(output, path, rows)
    if failures:
        parser.exit(
            1, f"Benchmark failed on {len(failures)} instances: {', '.join(failures)}\n"
        )


if __name__ == "__main__":
    main()
