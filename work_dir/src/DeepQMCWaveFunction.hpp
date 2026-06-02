#pragma once

#include <string>
#include <vector>

class DeepQMCWaveFunction {
 public:
  explicit DeepQMCWaveFunction(std::string model_path);

  double evaluate(const std::vector<double>& nuclear_coords,
                  const std::vector<double>& electron_coords,
                  int mol_idx,
                  int batch_size,
                  int n_elec) const;

  double gradient(const std::vector<double>& nuclear_coords,
                  const std::vector<double>& electron_coords,
                  int mol_idx,
                  int batch_size,
                  int n_elec) const;

  double laplacian(const std::vector<double>& nuclear_coords,
                   const std::vector<double>& electron_coords,
                   int mol_idx,
                   int batch_size,
                   int n_elec) const;

 private:
  std::string model_path_;
};
