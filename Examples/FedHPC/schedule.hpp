// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cstdint>
#include <istream>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace fedhpc {
using Units = std::int64_t;

struct Option {
  int type, duration, first, last;
  Units cost;
};

struct Job {
  int nodes, weight;
  std::vector<Option> options;
};

struct Type {
  int capacity;
  Units fixedCost;
  std::vector<int> available;
};

struct Genome {
  std::vector<int> order;
  std::vector<int> option;
};

struct Schedule {
  std::vector<int> starts;
  Units completion = 0;
  Units cost = 0;
  int missing = 0;
};

using Capacity = std::vector<std::vector<int>>;

inline int earliestStart(const Job& job, const Option& option,
                         const std::vector<int>& slots) {
  if (slots.empty()) return option.first;
  int start = option.first;
  for (int slot = start; start <= option.last && slot - start < option.duration;
       ++slot)
    if (slots[slot] < job.nodes) start = slot + 1;
  return start <= option.last ? start : -1;
}

inline void reserve(const Job& job, const Option& option, int start,
                    std::vector<int>& slots) {
  if (slots.empty()) return;
  for (int offset = 0; offset < option.duration; ++offset)
    slots[start + offset] -= job.nodes;
}

inline Units completionContribution(const Job& job, const Option& option,
                                    int start) {
  return Units{job.weight} * (Units{start} + option.duration);
}

struct Problem {
  std::vector<Type> types;
  std::vector<Job> jobs;
  Units fastest, fastestCost, cheapest, cheapestCost;
  Genome fastSeed, cheapSeed;

  Capacity freeCapacity() const {
    Capacity free;
    free.reserve(types.size());
    for (const auto& type : types) free.push_back(type.available);
    return free;
  }

  // Serial schedule generation with an independent residual-capacity profile
  // for each finite type. Unlimited types can always start at their release.
  Schedule decode(const Genome& genome) const {
    auto free = freeCapacity();
    std::vector<bool> used(types.size());
    Schedule result;
    result.starts.resize(jobs.size(), -1);
    for (int j : genome.order) {
      const auto& job = jobs[j];
      const auto& option = job.options[genome.option[j]];
      auto& slots = free[option.type];
      int start = earliestStart(job, option, slots);
      if (start < 0) {
        ++result.missing;
        continue;
      }
      reserve(job, option, start, slots);
      result.starts[j] = start;
      result.completion += completionContribution(job, option, start);
      result.cost += option.cost;
      if (!used[option.type]) result.cost += types[option.type].fixedCost;
      used[option.type] = true;
    }
    return result;
  }

  double score(const Schedule& schedule, double alpha) const {
    const double timeRange = std::max<Units>(1, cheapest - fastest);
    const double costRange = std::max<Units>(1, fastestCost - cheapestCost);
    if (schedule.missing || schedule.completion > cheapest ||
        schedule.cost > fastestCost)
      return 2.0 + schedule.missing +
             std::max<Units>(0, schedule.completion - cheapest) / timeRange +
             std::max<Units>(0, schedule.cost - fastestCost) / costRange;
    if (cheapest == fastest || fastestCost == cheapestCost) return 0;
    return alpha * (schedule.completion - fastest) / timeRange +
           (1 - alpha) * (schedule.cost - cheapestCost) / costRange;
  }
};

template <class T>
T read(std::istream& input) {
  T value{};
  if (!(input >> value))
    throw std::runtime_error("Incomplete or invalid instance");
  return value;
}

inline Genome readSeed(std::istream& input, const std::vector<Job>& jobs) {
  Genome seed;
  std::vector<int> starts;
  for (const auto& job : jobs) {
    int option = read<int>(input);
    int start = read<int>(input);
    if (option < 0 || option >= static_cast<int>(job.options.size()) ||
        start < job.options[option].first || start > job.options[option].last)
      throw std::runtime_error("Invalid reference assignment");
    seed.option.push_back(option);
    starts.push_back(start);
  }
  seed.order.resize(jobs.size());
  std::iota(seed.order.begin(), seed.order.end(), 0);
  std::stable_sort(seed.order.begin(), seed.order.end(),
                   [&](int a, int b) { return starts[a] < starts[b]; });
  return seed;
}

inline Problem readProblem(std::istream& input) {
  Problem problem;
  int horizon = read<int>(input);
  int typeCount = read<int>(input);
  int jobCount = read<int>(input);
  if (horizon < 1 || typeCount < 0 || jobCount < 0)
    throw std::runtime_error("Invalid instance dimensions");
  for (int m = 0; m < typeCount; ++m) {
    Type type{read<int>(input), read<Units>(input), {}};
    if (type.capacity < -1 || type.fixedCost < 0)
      throw std::runtime_error("Invalid resource type");
    if (type.capacity >= 0) {
      for (int t = 0; t < horizon; ++t) {
        int available = read<int>(input);
        if (available < 0 || available > type.capacity)
          throw std::runtime_error("Invalid capacity profile");
        type.available.push_back(available);
      }
    }
    problem.types.push_back(std::move(type));
  }
  for (int j = 0; j < jobCount; ++j) {
    Job job{read<int>(input), read<int>(input), {}};
    int count = read<int>(input);
    if (job.nodes < 1 || job.weight < 0 || count < 1)
      throw std::runtime_error("Invalid job");
    for (int k = 0; k < count; ++k) {
      Option option{read<int>(input), read<int>(input), read<int>(input),
                    read<int>(input), read<Units>(input)};
      if (option.type < 0 || option.type >= typeCount || option.duration < 1 ||
          option.first < 0 || option.last < option.first || option.cost < 0)
        throw std::runtime_error("Invalid placement option");
      int capacity = problem.types[option.type].capacity;
      if (capacity >= 0 &&
          (job.nodes > capacity || option.last > horizon - option.duration))
        throw std::runtime_error(
            "Placement exceeds finite capacity or horizon");
      job.options.push_back(option);
    }
    problem.jobs.push_back(std::move(job));
  }
  problem.fastest = read<Units>(input);
  problem.fastestCost = read<Units>(input);
  problem.cheapest = read<Units>(input);
  problem.cheapestCost = read<Units>(input);
  if (problem.fastest > problem.cheapest ||
      problem.fastestCost < problem.cheapestCost)
    throw std::runtime_error("Invalid objective ranges");
  problem.fastSeed = readSeed(input, problem.jobs);
  problem.cheapSeed = readSeed(input, problem.jobs);
  const auto fast = problem.decode(problem.fastSeed);
  const auto cheap = problem.decode(problem.cheapSeed);
  for (const auto& schedule : {fast, cheap})
    if (schedule.missing || schedule.completion < problem.fastest ||
        schedule.completion > problem.cheapest ||
        schedule.cost < problem.cheapestCost ||
        schedule.cost > problem.fastestCost)
      throw std::runtime_error(
          "Initial schedule lies outside reference bounds");
  return problem;
}
}  // namespace fedhpc
