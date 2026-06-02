cmake_minimum_required(VERSION 3.21)
project(noneq_dmft CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)

add_executable(deepqmc_infer
    main.cpp
    DeepQMCWaveFunction.cpp
)
target_include_directories(deepqmc_infer PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${Python3_INCLUDE_DIRS})
target_link_libraries(deepqmc_infer PRIVATE Python3::Module)
