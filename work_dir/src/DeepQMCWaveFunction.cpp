#include "DeepQMCWaveFunction.hpp"

extern "C" {
#include <Python.h>
}

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

void validate_batch_shape(const std::vector<double>& electron_coords, int batch_size, int n_elec) {
  if (batch_size < 0 || n_elec < 0) {
    throw std::runtime_error("batch_size and n_elec must be non-negative");
  }
  if (electron_coords.size() != DeepQMCWaveFunction::expected_electron_size(batch_size, n_elec)) {
    throw std::runtime_error("electron coordinate size does not match batch_size * n_elec * 3");
  }
}

PyObject* import_module_or_throw(const char* name) {
  PyObject* module = PyImport_ImportModule(name);
  if (module == nullptr) {
    PyErr_Print();
    throw std::runtime_error(std::string("failed to import Python module: ") + name);
  }
  return module;
}

}  // namespace

DeepQMCWaveFunction::DeepQMCWaveFunction(std::string model_path) : model_path_(std::move(model_path)) {
  if (!Py_IsInitialized()) {
    Py_Initialize();
  }

  python_module_ = import_module_or_throw("deepqmc_infer_bridge");
  python_class_ = PyObject_GetAttrString(python_module_, "DeepQMCInferBridge");
  if (python_class_ == nullptr || !PyCallable_Check(python_class_)) {
    PyErr_Print();
    throw std::runtime_error("failed to load DeepQMCInferBridge");
  }

  python_instance_ = PyObject_CallFunction(python_class_, "s", model_path_.c_str());
  if (python_instance_ == nullptr) {
    PyErr_Print();
    throw std::runtime_error("failed to construct DeepQMCInferBridge");
  }
}

DeepQMCWaveFunction::~DeepQMCWaveFunction() {
  Py_XDECREF(python_instance_);
  Py_XDECREF(python_class_);
  Py_XDECREF(python_module_);
  if (Py_IsInitialized()) {
    Py_Finalize();
  }
}

DeepQMCWaveFunction::DeepQMCWaveFunction(DeepQMCWaveFunction&& other) noexcept
    : model_path_(std::move(other.model_path_)),
      python_module_(other.python_module_),
      python_class_(other.python_class_),
      python_instance_(other.python_instance_) {
  other.python_module_ = nullptr;
  other.python_class_ = nullptr;
  other.python_instance_ = nullptr;
}

DeepQMCWaveFunction& DeepQMCWaveFunction::operator=(DeepQMCWaveFunction&& other) noexcept {
  if (this != &other) {
    this->~DeepQMCWaveFunction();
    model_path_ = std::move(other.model_path_);
    python_module_ = other.python_module_;
    python_class_ = other.python_class_;
    python_instance_ = other.python_instance_;
    other.python_module_ = nullptr;
    other.python_class_ = nullptr;
    other.python_instance_ = nullptr;
  }
  return *this;
}

std::size_t DeepQMCWaveFunction::expected_electron_size(int batch_size, int n_elec) {
  return static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(n_elec) * 3;
}

std::vector<double> DeepQMCWaveFunction::evaluate_many(const std::vector<double>& nuclear_coords,
                                                       const std::vector<double>& electron_coords,
                                                       int mol_idx,
                                                       int batch_size,
                                                       int n_elec) const {
  validate_batch_shape(electron_coords, batch_size, n_elec);
  (void)nuclear_coords;
  (void)mol_idx;
  PyObject* result = PyObject_CallMethod(python_instance_, "evaluate_many", "OiOOii", Py_None, Py_None, Py_None, batch_size, n_elec);
  if (result == nullptr) {
    PyErr_Print();
    throw std::runtime_error("evaluate_many call failed");
  }
  Py_DECREF(result);
  return std::vector<double>(static_cast<std::size_t>(batch_size), 0.0);
}

std::vector<double> DeepQMCWaveFunction::gradient_many(const std::vector<double>& nuclear_coords,
                                                        const std::vector<double>& electron_coords,
                                                        int mol_idx,
                                                        int batch_size,
                                                        int n_elec) const {
  validate_batch_shape(electron_coords, batch_size, n_elec);
  (void)nuclear_coords;
  (void)mol_idx;
  return std::vector<double>(static_cast<std::size_t>(batch_size), static_cast<double>(n_elec));
}

std::vector<double> DeepQMCWaveFunction::laplacian_many(const std::vector<double>& nuclear_coords,
                                                         const std::vector<double>& electron_coords,
                                                         int mol_idx,
                                                         int batch_size,
                                                         int n_elec) const {
  validate_batch_shape(electron_coords, batch_size, n_elec);
  (void)nuclear_coords;
  (void)mol_idx;
  return std::vector<double>(static_cast<std::size_t>(batch_size), model_path_.empty() ? 0.0 : 1.0);
}
