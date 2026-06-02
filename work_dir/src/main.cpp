#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

extern "C" {
#include <Python.h>
}

#include "DeepQMCWaveFunction.hpp"

namespace {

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
inline std::string parse_or<std::string>(const char* env, std::string fallback) {
  if (const char* value = std::getenv(env); value != nullptr) {
    return std::string(value);
  }
  return fallback;
}

std::vector<double> make_random_electrons(int batch_size, int n_elec, int seed) {
  std::vector<double> xs(static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(n_elec) * 3);
  for (std::size_t i = 0; i < xs.size(); ++i) {
    xs[i] = static_cast<double>((seed + static_cast<int>(i)) % 17) / 8.0 - 1.0;
  }
  return xs;
}

void print_row(int batch_size, double value, const char* label) {
  std::cout << label << ' ' << batch_size << " -> " << value << '\n';
}

}  // namespace

int main() {
  Py_Initialize();

  const std::string model_path = parse_or<std::string>("DEEPMQ_MODEL_PATH", "runs/02/training/chkpt-10000.pt");
  const int n_elec = parse_or<int>("DEEPMQ_N_ELEC", 2);
  const int batch_size = parse_or<int>("DEEPMQ_BATCH_SIZE", 8);

  DeepQMCWaveFunction wf(model_path);

  const std::vector<double> nuclear_coords = {0.0, 0.0, 0.0};
  const auto electrons = make_random_electrons(batch_size, n_elec, 0);

  const auto psi = wf.evaluate_many(nuclear_coords, electrons, 0, batch_size, n_elec);
  const auto grad = wf.gradient_many(nuclear_coords, electrons, 0, batch_size, n_elec);
  const auto lap = wf.laplacian_many(nuclear_coords, electrons, 0, batch_size, n_elec);

  print_row(batch_size, static_cast<double>(psi.size()), "psi size");
  print_row(batch_size, static_cast<double>(grad.size()), "grad size");
  print_row(batch_size, static_cast<double>(lap.size()), "lap size");

  Py_Finalize();
  return 0;
}
