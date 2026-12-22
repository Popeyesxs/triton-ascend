# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# The host UBSan checks use the same source lists and MLIR link interfaces.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  cmake_minimum_required(VERSION 3.20)
  project(BatchContracts LANGUAGES CXX C)
  set(CMAKE_CXX_STANDARD 17)
  find_package(MLIR REQUIRED CONFIG)
  include_directories(../../include ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
  set(_BLOCK_BATCHING_LIB ${CMAKE_CURRENT_SOURCE_DIR}/../../lib/TritonToGraph/BlockBatching)
  add_compile_options(-O1 -g -fsanitize=undefined -fno-sanitize-recover=all)
  add_link_options(-fsanitize=undefined)
  enable_testing()
endif()

add_executable(TestAscendBatchEffectProjection
  EffectProjectionTest.cpp
  ${_BLOCK_BATCHING_LIB}/BatchFactsJSON.cpp
)

add_executable(TestAscendBatchAffineProfiles
  AffineProfilesTest.cpp
  ${_BLOCK_BATCHING_LIB}/BatchAffine.cpp
  ${_BLOCK_BATCHING_LIB}/BatchLayoutAnalysis.cpp
  ${_BLOCK_BATCHING_LIB}/BatchFactsJSON.cpp
  ${_BLOCK_BATCHING_LIB}/BatchRangeAnalysis.cpp
  ${_BLOCK_BATCHING_LIB}/BatchLoopSchedule.cpp
  ${_BLOCK_BATCHING_LIB}/BatchLoopLegality.cpp
)

target_link_libraries(TestAscendBatchAffineProfiles PRIVATE MLIRDialectUtils)

foreach(_batch_check TestAscendBatchEffectProjection TestAscendBatchAffineProfiles)
  target_sources(${_batch_check} PRIVATE
    ${_BLOCK_BATCHING_LIB}/../BlockValueBuilder.cpp
    ${_BLOCK_BATCHING_LIB}/BatchProjection.cpp)
  target_link_libraries(${_batch_check} PRIVATE MLIRAnalysis MLIRArithDialect MLIRArithUtils MLIRIR)
  if(NOT MSVC)
    # AffineProfilesTest states its contract with assert(); a release build
    # would otherwise define NDEBUG and leave an empty executable passing.
    target_compile_options(${_batch_check} PRIVATE -fno-rtti -UNDEBUG)
  endif()
  add_test(NAME ${_batch_check} COMMAND ${_batch_check})
  if(TARGET TritonUnitTests)
    add_dependencies(TritonUnitTests ${_batch_check})
  endif()
endforeach()
