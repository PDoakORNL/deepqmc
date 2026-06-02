#include "DeepQMCWaveFunction.hpp"

#include <cstddef>
#include <stdexcept>
#include <utility>

namespace {

void validate_batch_shape(const std::vector<double>& electron_coords, int batch_size, int n_elec) {
  const std::size_t expected = static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(n_elec) * 3;
  if (batch_size < 0 || n_elec < 0) {
    throw std::runtime_error("batch_size and n_elec must be non-negative");
  }
  if (electron_coords.size() != expected) {
    throw std::runtime_error("electron coordinate size does not match batch_size * n_elec * 3");
  }
}

std::vector<double> dummy_batched_result(const std::vector<double>& electron_coords, double scale) {
  std::vector<double> result(electron_coords.size() / 3, 0.0);
  for (std::size_t i = 0; i < result.size(); ++i) {
    result[i] = electron_coords[3 * i] * scale + electron_coords[3 * i + 1] * 0.5 +
                electron_coords[3 * i + 2] * 0.25;
  }
  return result;
}

}  // namespace

DeepQMCWaveFunction::DeepQMCWaveFunction(std::string model_path) : model_path_(std::move(model_path)) {}

std::size_t DeepQMCWaveFunction::expected_electron_size(int batch_size, int n_elec) {
  return static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(n_elec) * 3;
}

std::vector<double> DeepQMCWaveFunction::evaluate_many(const std::vector<double>&,
                                                       const std::vector<double>& electron_coords,
                                                       int,
                                                       int batch_size,
                                                       int n_elec) const {
  validate_batch_shape(electron_coords, batch_size, n_elec);
  const double scale = model_path_.empty() ? 0.0 : 1.0;
  return dummy_batched_result(electron_coords, scale);
}

std::vector<double> DeepQMCWaveFunction::gradient_many(const std::vector<double>&,
                                                        const std::vector<double>& electron_coords,
                                                        int,
                                                        int batch_size,
                                                        int n_elec) const {
  validate_batch_shape(electron_coords, batch_size, n_elec);
  return std::vector<double>(static_cast<std::size_t>(batch_size), static_cast<double>(n_elec));
}

std::vector<double> DeepQMCWaveFunction::laplacian_many(const std::vector<double>&,
                                                         const std::vector<double>& electron_coords,
                                                         int,
                                                         int batch_size,
                                                         int n_elec) const {
  validate_batch_shape(electron_coords, batch_size, n_elec);
  return std::vector<double>(static_cast<std::size_t>(batch_size), model_path_.empty() ? 0.0 : 1.0);
}
