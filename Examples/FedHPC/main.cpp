// SPDX-License-Identifier: MIT
#include <OptFCore/EA/RK/FDecoderOpRK.hpp>
#include <OptFCore/FConstructive.hpp>
#include <OptFCore/FEvaluator.hpp>
#include <OptFCore/FMove.hpp>
#include <OptFCore/FNS.hpp>
#include <OptFrame/Heuristics/EA/RK/BRKGA.hpp>
#include <OptFrame/Heuristics/ILS/ILSL.hpp>
#include <OptFrame/Heuristics/SA/BasicSA.hpp>
#include <OptFrame/Search/InitialSearch.hpp>
#include <array>
#include <chrono>
#include <cmath>
#include <deque>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>

#include "schedule.hpp"

namespace fedhpc {
using namespace optframe;
using Eval = Evaluation<>;
using State = std::pair<Genome, Eval>;
using ScheduleEvaluator = Evaluator<Genome, Eval, State>;

std::ostream& operator<<(std::ostream& out, const Genome& genome) {
  for (int j : genome.order) out << j << "=" << genome.option[j] << " ";
  return out;
}

std::ostream& operator<<(std::ostream& out, const State& state) {
  return out << state.second;
}

struct Edit {
  bool placement;
  int first, second;
  bool operator==(const Edit&) const = default;

  friend std::ostream& operator<<(std::ostream& out, const Edit& edit) {
    return out << (edit.placement ? "placement " : "swap ") << edit.first << ' '
               << edit.second;
  }
};

Edit apply(const Edit& edit, State& state) {
  auto& genome = state.first;
  if (edit.placement) {
    int old = std::exchange(genome.option[edit.first], edit.second);
    return {true, edit.first, old};
  }
  std::swap(genome.order[edit.first], genome.order[edit.second]);
  return edit;
}

template <class SampleEdit>
State tabuSearch(State initial, const SampleEdit& sample,
                 ScheduleEvaluator& evaluator, const StopCriteria<Eval>& stop) {
  constexpr int sampleSize = 16;
  constexpr int tenure = 7;
  State best = initial;
  State current = std::move(initial);
  std::deque<Edit> tabu;
  while (!stop.shouldStop()) {
    std::optional<State> next;
    Edit undo{};
    for (int i = 0; i < sampleSize && !stop.shouldStop(); ++i) {
      const Edit edit = sample(current);
      State candidate = current;
      const Edit reverse = apply(edit, candidate);
      candidate.second = evaluator.evaluate(candidate.first);
      const bool improvesBest =
          evaluator.betterStrict(candidate.second, best.second);
      if (!improvesBest &&
          std::find(tabu.begin(), tabu.end(), edit) != tabu.end())
        continue;
      if (!next || evaluator.betterStrict(candidate.second, next->second)) {
        next = std::move(candidate);
        undo = reverse;
      }
    }
    if (!next) {
      tabu.clear();
      continue;
    }
    current = std::move(*next);
    if (evaluator.betterStrict(current.second, best.second)) best = current;
    tabu.push_back(undo);
    if (tabu.size() > tenure) tabu.pop_front();
  }
  return best;
}

State lateAcceptance(State initial, NS<State>& neighborhood,
                     ScheduleEvaluator& evaluator,
                     const StopCriteria<Eval>& stop) {
  std::array<double, 64> history;
  history.fill(initial.second.evaluation());
  State best = initial;
  State current = std::move(initial);
  size_t slot = 0;
  while (!stop.shouldStop()) {
    State candidate = current;
    neighborhood.randomMove(candidate)->applyUpdate(candidate);
    evaluator.reevaluate(candidate);
    const double score = candidate.second.evaluation();
    if (score <= history[slot] || score <= current.second.evaluation())
      current = std::move(candidate);
    history[slot] = current.second.evaluation();
    slot = (slot + 1) % history.size();
    if (evaluator.betterStrict(current.second, best.second)) best = current;
  }
  return best;
}

using Keys = std::vector<double>;
using KeyState = std::pair<Keys, Eval>;

class AnchoredPopulation final : public RandomKeysInitEPop<Eval> {
  Keys anchor;
  sref<RandGen> random;
  bool initial = true;

 public:
  AnchoredPopulation(Keys anchor, sref<RandGen> random)
      : RandomKeysInitEPop<Eval>(anchor.size(), random),
        anchor(std::move(anchor)),
        random(random) {}

  VEPopulation<KeyState> generateEPopulation(unsigned count,
                                             double seconds) override {
    auto population =
        RandomKeysInitEPop<Eval>::generateEPopulation(count, seconds);
    if (initial) {
      initial = false;
      population.front().first = anchor;
      for (unsigned i = 1; i < count; ++i)
        for (size_t k = 0; k < anchor.size(); ++k)
          if (random->rand01() >= 0.02) population[i].first[k] = anchor[k];
    }
    return population;
  }
};

State brkgaSearch(const Problem& problem, State best,
                  ScheduleEvaluator& evaluator, sref<RandGen> random,
                  const StopCriteria<Eval>& stop) {
  const size_t size = problem.jobs.size();
  Keys anchor(2 * size);
  for (size_t rank = 0; rank < size; ++rank) {
    int j = best.first.order[rank];
    anchor[j] = (rank + 0.5) / size;
    anchor[size + j] =
        (best.first.option[j] + 0.5) / problem.jobs[j].options.size();
  }
  sref<InitialEPopulation<KeyState>> population{
      new AnchoredPopulation(std::move(anchor), random)};
  sref<DecoderRandomKeys<State, double>> decoder{
      new FDecoderOpRK<State, double, MinOrMax::MINIMIZE>{
          [&](const Keys& keys,
              bool needsSolution) -> std::pair<Eval, std::optional<Genome>> {
            // RKGA checks the stop condition between generations. Keep only
            // evaluated candidates, including those from its last partial
            // batch.
            if (stop.shouldStop())
              return {Eval{std::numeric_limits<double>::max()},
                      needsSolution ? std::optional{best.first} : std::nullopt};
            Genome genome;
            genome.order.resize(size);
            std::iota(genome.order.begin(), genome.order.end(), 0);
            std::sort(genome.order.begin(), genome.order.end(),
                      [&](int a, int b) {
                        return std::pair{keys[a], a} < std::pair{keys[b], b};
                      });
            for (size_t j = 0; j < size; ++j)
              genome.option.push_back(keys[size + j] *
                                      problem.jobs[j].options.size());
            Eval value = evaluator.evaluate(genome);
            if (evaluator.betterStrict(value, best.second))
              best = {genome, value};
            return {value, needsSolution ? std::optional{std::move(genome)}
                                         : std::nullopt};
          }}};
  BRKGA<State> ga(decoder, population, 50, std::numeric_limits<int>::max(), 0.2,
                  0.2, 0.7, random);
  ga.setMessageLevel(modlog::LogLevel::Disabled);
  ga.search(stop);
  return best;
}

class SampledDescent final : public LocalSearch<State> {
  sref<GeneralEvaluator<State>> evaluator;
  sref<NS<State>> neighborhood;
  int missLimit;

 public:
  SampledDescent(sref<GeneralEvaluator<State>> evaluator,
                 sref<NS<State>> neighborhood, int missLimit = 64)
      : evaluator(evaluator),
        neighborhood(neighborhood),
        missLimit(missLimit) {}

  SearchStatus searchFrom(State& state,
                          const StopCriteria<Eval>& stop) override {
    for (int misses = 0; misses < missLimit && !stop.shouldStop(); ++misses) {
      auto candidate = state;
      neighborhood->randomMove(candidate)->applyUpdate(candidate);
      evaluator->reevaluate(candidate);
      if (evaluator->betterStrict(candidate.second, state.second)) {
        state = std::move(candidate);
        misses = -1;
      }
    }
    return SearchStatus::NO_REPORT;
  }
};

State variableNeighborhoodSearch(State best, ScheduleEvaluator& evaluator,
                                 NS<State>& neighborhood,
                                 LocalSearch<State>& descent,
                                 const StopCriteria<Eval>& stop,
                                 RandGen& random) {
  constexpr std::array strengths{2, 4, 8};
  descent.searchFrom(best, stop);
  size_t level = 0;
  while (!stop.shouldStop()) {
    State candidate = best;
    auto& order = candidate.first.order;
    if (level == 0 && order.size() > 1) {
      // Insert one job at a distinct position instead of swapping two jobs.
      const size_t from = random.rand(order.size());
      size_t to = random.rand(order.size() - 1);
      if (to >= from) ++to;
      if (from < to)
        std::rotate(order.begin() + from, order.begin() + from + 1,
                    order.begin() + to + 1);
      else
        std::rotate(order.begin() + to, order.begin() + from,
                    order.begin() + from + 1);
    } else {
      for (int i = 0; i < strengths[level]; ++i)
        neighborhood.randomMove(candidate)->applyUpdate(candidate);
    }
    candidate.second = evaluator.evaluate(candidate.first);
    descent.searchFrom(candidate, stop);
    if (evaluator.betterStrict(candidate.second, best.second)) {
      best = std::move(candidate);
      level = 0;
    } else {
      level = (level + 1) % strengths.size();
    }
  }
  return best;
}

Genome greedyRandomized(const Problem& problem, Genome genome, double weight,
                        RandGen& random) {
  const double timeWeight = weight / (problem.cheapest - problem.fastest);
  const double costWeight =
      (1 - weight) / (problem.fastestCost - problem.cheapestCost);
  auto free = problem.freeCapacity();
  std::vector<bool> used(problem.types.size());
  struct Placement {
    int option, start;
    double score;
  };
  std::vector<Placement> choices;
  for (size_t i = 0; i < genome.order.size(); ++i) {
    const size_t width = std::min<size_t>(4, genome.order.size() - i);
    const size_t pick = i + random.rand(width);
    std::rotate(genome.order.begin() + i, genome.order.begin() + pick,
                genome.order.begin() + pick + 1);
    const int j = genome.order[i];
    const auto& job = problem.jobs[j];
    double low = std::numeric_limits<double>::infinity();
    double high = -low;
    choices.clear();
    for (size_t k = 0; k < job.options.size(); ++k) {
      const auto& option = job.options[k];
      const int start = earliestStart(job, option, free[option.type]);
      if (start < 0) continue;
      const Units cost =
          option.cost +
          (used[option.type] ? 0 : problem.types[option.type].fixedCost);
      const double score =
          timeWeight * completionContribution(job, option, start) +
          costWeight * cost;
      choices.push_back({static_cast<int>(k), start, score});
      low = std::min(low, score);
      high = std::max(high, score);
    }
    if (choices.empty()) continue;
    const double cutoff = low + 0.08 * (high - low);
    std::erase_if(choices,
                  [&](const Placement& entry) { return entry.score > cutoff; });
    const auto& chosen = choices[random.rand(choices.size())];
    const auto& option = job.options[chosen.option];
    genome.option[j] = chosen.option;
    reserve(job, option, chosen.start, free[option.type]);
    used[option.type] = true;
  }
  return genome;
}

State graspSearch(const Problem& problem, State initial, double alpha,
                  ScheduleEvaluator& evaluator, LocalSearch<State>& descent,
                  const StopCriteria<Eval>& stop, RandGen& random) {
  State best = initial;
  descent.searchFrom(best, stop);
  while (!stop.shouldStop()) {
    const double constructionWeight = (alpha + random.rand01()) / 2;
    State candidate{
        greedyRandomized(problem, initial.first, constructionWeight, random),
        Eval{}};
    evaluator.reevaluate(candidate);
    descent.searchFrom(candidate, stop);
    if (evaluator.betterStrict(candidate.second, best.second))
      best = std::move(candidate);
  }
  return best;
}

class BudgetedKick final : public ILSLPerturbationLPlus2<State> {
 public:
  using ILSLPerturbationLPlus2<State>::ILSLPerturbationLPlus2;

  void perturb(State& state, const StopCriteria<Eval>& stop,
               int level) override {
    if (!stop.shouldStop())
      ILSLPerturbationLPlus2<State>::perturb(state, stop, std::min(level, 14));
  }
};

State search(const Problem& problem, const std::string& method, double alpha,
             unsigned seed, int budget, int& evaluations) {
  const auto fast = problem.decode(problem.fastSeed);
  const auto cheap = problem.decode(problem.cheapSeed);
  State initial{problem.fastSeed, Eval{problem.score(fast, alpha)}};
  if (problem.score(cheap, alpha) < initial.second.evaluation())
    initial = {problem.cheapSeed, Eval{problem.score(cheap, alpha)}};
  std::vector<int> mutableJobs;
  for (int j = 0; j < static_cast<int>(problem.jobs.size()); ++j)
    if (problem.jobs[j].options.size() > 1) mutableJobs.push_back(j);
  const int size = problem.jobs.size();
  if (method == "anchor" || (size < 2 && mutableJobs.empty()) ||
      initial.second.evaluation() == 0)
    return initial;

  sref<RandGen> random{new RandGen(seed)};
  sref<ScheduleEvaluator> evaluator{
      new FEvaluator<State, MinOrMax::MINIMIZE>{[&](const Genome& genome) {
        ++evaluations;
        return Eval{problem.score(problem.decode(genome), alpha)};
      }}};
  StopCriteria<Eval> stop{[&](const auto&) { return evaluations >= budget; }};
  if (method == "brkga")
    return brkgaSearch(problem, initial, *evaluator, random, stop);
  auto sample = [&](const State& state) -> Edit {
    if (!mutableJobs.empty() && (size < 2 || random->rand(2) == 0)) {
      int j = mutableJobs[random->rand(mutableJobs.size())];
      int option = random->rand(problem.jobs[j].options.size() - 1);
      if (option >= state.first.option[j]) ++option;
      return {true, j, option};
    }
    int a = random->rand(size);
    int b = random->rand(size - 1);
    if (b >= a) ++b;
    return {false, std::min(a, b), std::max(a, b)};
  };
  if (method == "tabu") return tabuSearch(initial, sample, *evaluator, stop);
  sref<NS<State>> neighborhood{new FNS<State>{[&](const State& state) {
    return std::make_unique<FMove<Edit, State>>(sample(state), apply);
  }}};
  if (method == "lahc")
    return lateAcceptance(initial, *neighborhood, *evaluator, stop);
  if (method == "vns") {
    SampledDescent descent(evaluator, neighborhood, 32);
    return variableNeighborhoodSearch(initial, *evaluator, *neighborhood,
                                      descent, stop, *random);
  }
  if (method == "grasp") {
    SampledDescent descent(evaluator, neighborhood);
    return graspSearch(problem, initial, alpha, *evaluator, descent, stop,
                       *random);
  }
  sref<Constructive<Genome>> constructive{
      new FConstructive<Genome>{[&]() { return initial.first; }}};
  sref<InitialSearch<State>> start{
      new BasicInitialSearch<State>(constructive, evaluator)};

  if (method == "sa") {
    BasicSA<State> sa(evaluator, start, neighborhood, 0.9, budget / 70, 0.05,
                      random);
    sa.setMessageLevel(modlog::LogLevel::Disabled);
    return sa.searchBy(stop, initial).best.value();
  }
  sref<LocalSearch<State>> descent{new SampledDescent(evaluator, neighborhood)};
  sref<ILSLPerturbation<State>> kick{
      new BudgetedKick(evaluator, neighborhood, random)};
  ILSL<State> ils(evaluator, start, descent, kick, 5,
                  std::numeric_limits<int>::max());
  ils.setMessageLevel(modlog::LogLevel::Disabled);
  return ils.searchBy(stop, initial).best.value();
}
}  // namespace fedhpc

int main(int argc, char** argv) {
  try {
    if (argc != 5)
      throw std::runtime_error(
          "Usage: fedhpc-optframe anchor|sa|ils|tabu|brkga|lahc|vns|grasp "
          "ALPHA SEED BUDGET");
    const std::string method = argv[1];
    const double alpha = std::stod(argv[2]);
    const auto seed = std::stoul(argv[3]);
    const int budget = std::stoi(argv[4]);
    if ((method != "anchor" && method != "sa" && method != "ils" &&
         method != "tabu" && method != "brkga" && method != "lahc" &&
         method != "vns" && method != "grasp") ||
        !std::isfinite(alpha) || alpha < 0 || alpha > 1 || budget < 1 ||
        seed > std::numeric_limits<unsigned>::max())
      throw std::runtime_error("Invalid method, alpha, seed or budget");
    const auto problem = fedhpc::readProblem(std::cin);
    int evaluations = 0;
    const auto begin = std::chrono::steady_clock::now();
    const auto best =
        fedhpc::search(problem, method, alpha, seed, budget, evaluations);
    const auto schedule = problem.decode(best.first);
    const auto elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - begin)
            .count();
    const double score = problem.score(schedule, alpha);
    if (score > 1.0 + 1e-12 || evaluations > budget)
      throw std::runtime_error("Search returned an invalid result");
    std::cout << std::setprecision(17) << score << ' ' << evaluations << ' '
              << elapsed << '\n';
    for (size_t j = 0; j < problem.jobs.size(); ++j)
      std::cout << problem.jobs[j].options[best.first.option[j]].type << ' '
                << schedule.starts[j] << '\n';
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
