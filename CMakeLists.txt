cmake_minimum_required(VERSION 3.20)
project(llm_inference_engine CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(gpt2 src/main.cpp src/gpt2.cpp src/ops.cpp)