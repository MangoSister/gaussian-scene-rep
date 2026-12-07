cmake_minimum_required(VERSION 3.23)

project(gsr LANGUAGES CUDA CXX C)

include(cmake/gsr_core.cmake)

gsr_add_executable(gsr)
