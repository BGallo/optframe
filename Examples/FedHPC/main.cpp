// SPDX-License-Identifier: MIT
#include <OptFCore/FConstructive.hpp>
#include <OptFCore/FEvaluator.hpp>
#include <OptFCore/FMove.hpp>
#include <OptFCore/FNS.hpp>
#include <OptFrame/Heuristics/ILS/ILSL.hpp>
#include <OptFrame/Heuristics/SA/BasicSA.hpp>
#include <OptFrame/Search/InitialSearch.hpp>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>

#include "schedule.hpp"

namespace fedhpc {
using namespace optframe;
using Eval = Evaluation<>;
using State = std::pair<Genome, Eval>;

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

class SampledDescent final : public LocalSearch<State> {
  sref<GeneralEvaluator<State>> evaluator;
  sref<NS<State>> neighborhood;

 public:
  SampledDescent(sref<GeneralEvaluator<State>> evaluator,
                 sref<NS<State>> neighborhood)
      : evaluator(evaluator), neighborhood(neighborhood) {}

  SearchStatus searchFrom(State& state,
                          const StopCriteria<Eval>& stop) override {
    for (int misses = 0; misses < 64 && !stop.shouldStop(); ++misses) {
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
  sref<Evaluator<Genome, Eval, State>> evaluator{
      new FEvaluator<State, MinOrMax::MINIMIZE>{[&](const Genome& genome) {
        ++evaluations;
        return Eval{problem.score(problem.decode(genome), alpha)};
      }}};
  sref<NS<State>> neighborhood{new FNS<State>{[&](const State& state) {
    if (!mutableJobs.empty() && (size < 2 || random->rand(2) == 0)) {
      int j = mutableJobs[random->rand(mutableJobs.size())];
      int option = random->rand(problem.jobs[j].options.size() - 1);
      if (option >= state.first.option[j]) ++option;
      return std::make_unique<FMove<Edit, State>>(Edit{true, j, option}, apply);
    }
    int a = random->rand(size);
    int b = random->rand(size - 1);
    if (b >= a) ++b;
    return std::make_unique<FMove<Edit, State>>(Edit{false, a, b}, apply);
  }}};
  sref<Constructive<Genome>> constructive{
      new FConstructive<Genome>{[&]() { return initial.first; }}};
  sref<InitialSearch<State>> start{
      new BasicInitialSearch<State>(constructive, evaluator)};
  StopCriteria<Eval> stop{[&](const auto&) { return evaluations >= budget; }};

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
          "Usage: fedhpc-optframe anchor|sa|ils ALPHA SEED BUDGET");
    const std::string method = argv[1];
    const double alpha = std::stod(argv[2]);
    const auto seed = std::stoul(argv[3]);
    const int budget = std::stoi(argv[4]);
    if ((method != "anchor" && method != "sa" && method != "ils") ||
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
