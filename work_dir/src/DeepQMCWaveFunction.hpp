#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

typedef struct _object PyObject;

class DeepQMCWaveFunction {
 public:
  explicit DeepQMCWaveFunction(std::string model_path);
  ~DeepQMCWaveFunction();

  DeepQMCWaveFunction(const DeepQMCWaveFunction&) = delete;
  DeepQMCWaveFunction& operator=(const DeepQMCWaveFunction&) = delete;
  DeepQMCWaveFunction(DeepQMCWaveFunction&&) noexcept;
  DeepQMCWaveFunction& operator=(DeepQMCWaveFunction&&) noexcept;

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

  static std::size_t expected_electron_size(int batch_size, int n_elec);

 private:
  std::string model_path_;
  PyObject* python_module_ = nullptr;
  PyObject* python_class_ = nullptr;
  PyObject* python_instance_ = nullptr;

};
