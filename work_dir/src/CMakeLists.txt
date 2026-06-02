cmake_minimum_required(VERSION 3.21)
project(noneq_dmft CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(evaluate_many
    main.cpp
    DeepQMCWaveFunction.cpp
)
target_include_directories(evaluate_many PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
