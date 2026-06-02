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

  PyObject* py_nuclear = PyList_New(nuclear_coords.size());
  for (size_t i = 0; i < nuclear_coords.size(); ++i) PyList_SetItem(py_nuclear, i, PyFloat_FromDouble(nuclear_coords[i]));

  PyObject* py_electrons = PyList_New(electron_coords.size());
  for (size_t i = 0; i < electron_coords.size(); ++i) PyList_SetItem(py_electrons, i, PyFloat_FromDouble(electron_coords[i]));

  PyObject* result = PyObject_CallMethod(python_instance_, "evaluate_many", "O O i i i", 
                                        py_nuclear, py_electrons, PyLong_FromLong(mol_idx), 
                                        PyLong_FromLong(batch_size), PyLong_FromLong(n_elec));
  
  Py_DECREF(py_nuclear);
  Py_DECREF(py_electrons);

  if (result == nullptr) {
    PyErr_Print();
    throw std::runtime_error("evaluate_many call failed");
  }

  std::vector<double> out;
  if (PyList_Check(result)) {
    for (Py_ssize_t i = 0; i < PyList_Size(result); ++i) {
      out.push_back(PyFloat_AsDouble(PyList_GetItem(result, i)));
    }
  }
  Py_DECREF(result);
  return out;
}

std::vector<double> DeepQMCWaveFunction::gradient_many(const std::vector<double>& nuclear_coords,
                                                        const std::vector<double>& electron_coords,
                                                        int mol_idx,
                                                        int batch_size,
                                                        int n_elec) const {
  validate_batch_shape(electron_coords, batch_size, n_elec);

  PyObject* py_nuclear = PyList_New(nuclear_coords.size());
  for (size_t i = 0; i < nuclear_coords.size(); ++i) PyList_SetItem(py_nuclear, i, PyFloat_FromDouble(nuclear_coords[i]));

  PyObject* py_electrons = PyList_New(electron_coords.size());
  for (size_t i = 0; i < electron_coords.size(); ++i) PyList_SetItem(py_electrons, i, PyFloat_FromDouble(electron_coords[i]));

  PyObject* result = PyObject_CallMethod(python_instance_, "gradient_many", "O O i i i", 
                                        py_nuclear, py_electrons, PyLong_FromLong(mol_idx), 
                                        PyLong_FromLong(batch_size), PyLong_FromLong(n_elec));
  
  Py_DECREF(py_nuclear);
  Py_DECREF(py_electrons);

  if (result == nullptr) {
    PyErr_Print();
    throw std::runtime_error("gradient_many call failed");
  }

  std::vector<double> out;
  if (PyList_Check(result)) {
    for (Py_ssize_t i = 0; i < PyList_Size(result); ++i) {
      out.push_back(PyFloat_AsDouble(PyList_GetItem(result, i)));
    }
  }
  Py_DECREF(result);
  return out;
}

std::vector<double> DeepQMCWaveFunction::laplacian_many(const std::vector<double>& nuclear_coords,
                                                         const std::vector<double>& electron_coords,
                                                         int mol_idx,
                                                         int batch_size,
                                                         int n_elec) const {
  validate_batch_shape(electron_coords, batch_size, n_elec);

  PyObject* py_nuclear = PyList_New(nuclear_coords.size());
  for (size_t i = 0; i < nuclear_coords.size(); ++i) PyList_SetItem(py_nuclear, i, PyFloat_FromDouble(nuclear_coords[i]));

  PyObject* py_electrons = PyList_New(electron_coords.size());
  for (size_t i = 0; i < electron_coords.size(); ++i) PyList_SetItem(py_electrons, i, PyFloat_FromDouble(electron_coords[i]));

  PyObject* result = PyObject_CallMethod(python_instance_, "laplacian_many", "O O i i i", 
                                        py_nuclear, py_electrons, PyLong_FromLong(mol_idx), 
                                        PyLong_FromLong(batch_size), PyLong_FromLong(n_elec));
  
  Py_DECREF(py_nuclear);
  Py_DECREF(py_electrons);

  if (result == nullptr) {
    PyErr_Print();
    throw std::runtime_error("laplacian_many call failed");
  }

  std::vector<double> out;
  if (PyList_Check(result)) {
    for (Py_ssize_t i = 0; i < PyList_Size(result); ++i) {
      out.push_back(PyFloat_AsDouble(PyList_GetItem(result, i)));
    }
  }
  Py_DECREF(result);
  return out;
}
