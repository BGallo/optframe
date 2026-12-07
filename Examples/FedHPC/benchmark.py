# SPDX-License-Identifier: MIT
"""Benchmark OptFrame against the unreduced FedHPC space-time formulation."""

import argparse
import json
import math
import subprocess
from pathlib import Path
from time import perf_counter

from fedhpc.data import Instance
from fedhpc.formulations import SpaceTimeFormulation
from fedhpc.model import solve_f1, solve_f2, solve_weighted_sum


def objective_levels(instance, assignment):
    instance.check_schedule(assignment)
    completion = {
        j: start + instance.p_occ[j, m] for j, (m, start) in assignment.items()
    }
    return instance.f1_of(completion), instance.f2_of(assignment)


def encode(instance, fast, cheap):
    """Serialize a built Instance, including any post-build eligibility edits."""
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

    for reference in (fast, cheap):
        instance.check_schedule(reference.assignment)
    lines.append(
        [
            instance.f1_level(fast.f1),
            instance.f2_units(fast.f2),
            instance.f1_level(cheap.f1),
            instance.f2_units(cheap.f2),
        ]
    )
    for reference in (fast, cheap):
        for job in instance.jobs:
            m, start = reference.assignment[job.id]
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


def benchmark(instance, args):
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
        for method, seeds in [
            ("anchor", args.seeds[:1]),
            ("sa", args.seeds),
            ("ils", args.seeds),
        ]:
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
                if score < optimum - 1e-8:
                    raise ValueError(
                        f"OptFrame score {score} beats the certified optimum {optimum}"
                    )
                if not 0 <= evaluations <= args.budget:
                    raise ValueError(f"Invalid evaluation count: {evaluations}")
                gap = max(0.0, score - optimum)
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
                    "optimum": optimum,
                    "absolute_gap": gap,
                    "gap_percent": 100 * gap / optimum if optimum > 1e-10 else None,
                    "reference_seconds": reference_seconds,
                    "exact_seconds": exact_seconds,
                    "fastest": [fast.f1, fast.f2],
                    "cheapest": [cheap.f1, cheap.f2],
                }
                if args.schedules:
                    row["assignment"] = assignment
                yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=lambda p: Path(p).resolve())
    parser.add_argument("instances", nargs="+", type=Path)
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.25, 0.5, 0.75])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--budget", type=int, default=10_000)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--time-limit", type=float, default=120)
    parser.add_argument("--schedules", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        not all(0 <= a <= 1 for a in args.alphas)
        or not all(0 <= s < 2**32 for s in args.seeds)
        or not 0 < args.budget < 2**31
        or args.threads < 1
        or not math.isfinite(args.time_limit)
        or args.time_limit <= 0
    ):
        parser.error("Invalid alpha, seed, budget, thread count or time limit")

    with args.output.open("w") as output:
        for path in args.instances:
            instance = Instance.from_file(path)
            for row in benchmark(instance, args):
                print(
                    json.dumps(
                        dict(instance=path.stem, jobs=len(instance.jobs), **row)
                    ),
                    file=output,
                    flush=True,
                )


if __name__ == "__main__":
    main()
