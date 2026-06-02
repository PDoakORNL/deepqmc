#include "DeepQMCWaveFunction.hpp"

#include <numeric>
#include <stdexcept>

DeepQMCWaveFunction::DeepQMCWaveFunction(std::string model_path) : model_path_(std::move(model_path)) {}

double DeepQMCWaveFunction::evaluate(const std::vector<double>&,
                                     const std::vector<double>& electron_coords,
                                     int,
                                     int batch_size,
                                     int n_elec) const {
  const std::size_t expected = static_cast<std::size_t>(batch_size) * n_elec * 3;
  if (electron_coords.size() != expected) {
    throw std::runtime_error("electron coordinate size does not match batch_size * n_elec * 3");
  }

  return std::accumulate(electron_coords.begin(), electron_coords.end(), 0.0);
}

double DeepQMCWaveFunction::gradient(const std::vector<double>&,
                                     const std::vector<double>& electron_coords,
                                     int,
                                     int batch_size,
                                     int n_elec) const {
  const std::size_t expected = static_cast<std::size_t>(batch_size) * n_elec * 3;
  if (electron_coords.size() != expected) {
    throw std::runtime_error("electron coordinate size does not match batch_size * n_elec * 3");
  }

  return static_cast<double>(electron_coords.size());
}

double DeepQMCWaveFunction::laplacian(const std::vector<double>&,
                                      const std::vector<double>& electron_coords,
                                      int,
                                      int batch_size,
                                      int n_elec) const {
  const std::size_t expected = static_cast<std::size_t>(batch_size) * n_elec * 3;
  if (electron_coords.size() != expected) {
    throw std::runtime_error("electron coordinate size does not match batch_size * n_elec * 3");
  }

  return model_path_.empty() ? 0.0 : 1.0;
}
