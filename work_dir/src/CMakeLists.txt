cmake_minimum_required(VERSION 3.21)
project(noneq_dmft CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python3 REQUIRED COMPONENTS Interpreter)

execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import sysconfig; print(sysconfig.get_config_var('INCLUDEPY') or '')"
    OUTPUT_VARIABLE Python3_INCLUDE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR') or '')"
    OUTPUT_VARIABLE Python3_LIBRARY_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import sysconfig; print(sysconfig.get_config_var('LDLIBRARY') or '')"
    OUTPUT_VARIABLE Python3_LIBRARY_NAME
    OUTPUT_STRIP_TRAILING_WHITESPACE
)

if(NOT Python3_INCLUDE_DIR OR NOT EXISTS "${Python3_INCLUDE_DIR}/Python.h")
    message(FATAL_ERROR "Python3 headers not found; install the python development package in Spack")
endif()

if(NOT Python3_LIBRARY_DIR OR NOT Python3_LIBRARY_NAME)
    message(FATAL_ERROR "Python3 library not found; install the python development package in Spack")
endif()

find_library(Python3_LIBRARY
    NAMES ${Python3_LIBRARY_NAME}
    PATHS ${Python3_LIBRARY_DIR}
    NO_DEFAULT_PATH
    REQUIRED
)

add_executable(deepqmc_infer
    main.cpp
    DeepQMCWaveFunction.cpp
)
target_include_directories(deepqmc_infer PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${Python3_INCLUDE_DIR})
target_link_libraries(deepqmc_infer PRIVATE ${Python3_LIBRARY})
