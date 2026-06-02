#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "DeepQMCWaveFunction.hpp"

namespace {

using Clock = std::chrono::high_resolution_clock;

struct BenchmarkResult {
  double avg_ms;
  double ms_per_sample;
};

template <typename T>
T parse_or(const char* env, T fallback);

template <>
inline int parse_or<int>(const char* env, int fallback) {
  if (const char* value = std::getenv(env); value != nullptr) {
    return std::stoi(value);
  }
  return fallback;
}

template <>
inline double parse_or<double>(const char* env, double fallback) {
  if (const char* value = std::getenv(env); value != nullptr) {
    return std::stod(value);
  }
  return fallback;
}

template <>
inline std::string parse_or<std::string>(const char* env, std::string fallback) {
  if (const char* value = std::getenv(env); value != nullptr) {
    return std::string(value);
  }
  return fallback;
}

std::vector<double> make_random_electrons(int batch_size, int n_elec, int seed, double minval, double maxval) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<double> dist(minval, maxval);
  std::vector<double> xs(static_cast<std::size_t>(batch_size) * n_elec * 3);
  for (double& x : xs) x = dist(gen);
  return xs;
}

BenchmarkResult benchmark(const DeepQMCWaveFunction& wf,
                          const std::vector<double>& nuclear_coords,
                          int mol_idx,
                          int batch_size,
                          int n_elec,
                          int n_iters,
                          int warmup_iters) {
  auto r_init = make_random_electrons(batch_size, n_elec, 0, -1.0, 1.0);
  wf.evaluate(nuclear_coords, r_init, mol_idx, batch_size, n_elec);
  wf.gradient(nuclear_coords, r_init, mol_idx, batch_size, n_elec);
  wf.laplacian(nuclear_coords, r_init, mol_idx, batch_size, n_elec);

  std::vector<double> timings;
  timings.reserve(static_cast<std::size_t>(n_iters > warmup_iters ? n_iters - warmup_iters : 0));

  for (int i = 0; i < n_iters; ++i) {
    auto r_batch = make_random_electrons(batch_size, n_elec, i, -1.0, 1.0);

    const auto start = Clock::now();
    volatile double sink = 0.0;
    sink += wf.evaluate(nuclear_coords, r_batch, mol_idx, batch_size, n_elec);
    sink += wf.gradient(nuclear_coords, r_batch, mol_idx, batch_size, n_elec);
    sink += wf.laplacian(nuclear_coords, r_batch, mol_idx, batch_size, n_elec);
    (void)sink;
    const auto end = Clock::now();

    if (i >= warmup_iters) {
      const auto elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();
      timings.push_back(elapsed_ms);
    }
  }

  double sum = 0.0;
  for (double t : timings) sum += t;
  const double avg_ms = timings.empty() ? 0.0 : sum / static_cast<double>(timings.size());
  return {avg_ms, batch_size > 0 ? avg_ms / batch_size : 0.0};
}

}  // namespace

int main() {
  const std::string model_path = parse_or<std::string>("DEEPMQ_MODEL_PATH", "runs/02/training/chkpt-10000.pt");
  const int n_elec = parse_or<int>("DEEPMQ_N_ELEC", 2);
  const int n_iters = parse_or<int>("DEEPMQ_N_ITERS", 50);
  const int warmup_iters = parse_or<int>("DEEPMQ_WARMUP_ITERS", 10);
  const std::vector<int> batch_sizes = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512};

  DeepQMCWaveFunction wf(model_path);

  const std::vector<double> nuclear_coords = {0.0, 0.0, 0.0};
  std::cout << "Batch Size | Avg Time (ms) | Time per Sample (ms)\n";
  std::cout << "----------------------------------------------------\n";

  for (const int batch_size : batch_sizes) {
    const auto result = benchmark(wf, nuclear_coords, 0, batch_size, n_elec, n_iters, warmup_iters);
    std::cout << batch_size << " | " << result.avg_ms << " | " << result.ms_per_sample << '\n';
  }

  return 0;
}
