#pragma once

#include <cstddef>
#include <string>
#include <vector>

class DeepQMCWaveFunction {
 public:
  explicit DeepQMCWaveFunction(std::string model_path);

  std::vector<double> evaluate_many(const std::vector<double>& nuclear_coords,
                                    const std::vector<double>& electron_coords,
                                    int mol_idx,
                                    int batch_size,
                                    int n_elec) const;

  std::vector<double> gradient_many(const std::vector<double>& nuclear_coords,
                                   const std::vector<double>& electron_coords,
                                   int mol_idx,
                                   int batch_size,
                                   int n_elec) const;

  std::vector<double> laplacian_many(const std::vector<double>& nuclear_coords,
                                     const std::vector<double>& electron_coords,
                                     int mol_idx,
                                     int batch_size,
                                     int n_elec) const;

 private:
  std::string model_path_;
  static std::size_t expected_electron_size(int batch_size, int n_elec);
};
