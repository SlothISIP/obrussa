add_library(obrussa_catch2 STATIC ${CMAKE_SOURCE_DIR}/third_party/catch2/catch_amalgamated.cpp)
target_include_directories(obrussa_catch2 PUBLIC ${CMAKE_SOURCE_DIR}/third_party/catch2)
target_compile_definitions(obrussa_catch2 PRIVATE DO_NOT_USE_WMAIN)

add_executable(obrussa-kernel-tests
  test_golden.cpp
  test_nl.cpp
  test_nl_llm.cpp
  test_fit_probe.cpp
  test_construct.cpp
  test_physical.cpp
  test_clip_bound.cpp
  test_corpus.cpp
  test_rl_env.cpp
  test_ranker.cpp
  test_traynet.cpp
  test_pack.cpp
  test_en.cpp
  test_waste.cpp
  test_pipenet.cpp
  test_occwin.cpp
  test_stale.cpp
  test_im.cpp
  test_vr.cpp
  test_sd.cpp
  test_store_integrity.cpp
  test_journal_integrity.cpp
)
target_link_libraries(obrussa-kernel-tests PRIVATE obrussa_kernel obrussa_catch2)
target_compile_definitions(obrussa-kernel-tests PRIVATE
  OBRUSSA_PACKS_DIR="${CMAKE_SOURCE_DIR}/packs"
  OBRUSSA_BENCH_V1_DIR="${CMAKE_BINARY_DIR}/bench-v1"
  OBRUSSA_BENCH_DIR="${CMAKE_BINARY_DIR}/bench"
  OBRUSSA_GOLDEN_DIR="${CMAKE_SOURCE_DIR}/tests/golden"
  OBRUSSA_NL_LLM_H="${CMAKE_SOURCE_DIR}/kernel/include/obrussa/nl_llm.h"
  OBRUSSA_KERNEL_EXE="$<TARGET_FILE:obrussa-kernel>"
)
add_dependencies(obrussa-kernel-tests obrussa-kernel)

include(CTest)
# Default ctest / obrussa-kernel-tests (no args): Catch skips [.] so G10 load p95 stays off CI.
add_test(NAME obrussa_kernel_all_TEST_CASEs COMMAND obrussa-kernel-tests)
set_tests_properties(obrussa_kernel_all_TEST_CASEs PROPERTIES
  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)
if(OBRUSSA_OCCT_BIN_DIR)
  set_tests_properties(obrussa_kernel_all_TEST_CASEs PROPERTIES
    ENVIRONMENT "PATH=${OBRUSSA_OCCT_BIN_DIR};$ENV{PATH}"
  )
endif()

# Nightly G10: Catch [g10] + build target. Not an add_test — bare `ctest` must not run it.
if(OBRUSSA_OCCT_BIN_DIR)
  add_custom_target(obrussa_kernel_nightly_G10
    COMMAND ${CMAKE_COMMAND} -E env
      "PATH=${OBRUSSA_OCCT_BIN_DIR};$ENV{PATH}"
      $<TARGET_FILE:obrussa-kernel-tests> "[g10]"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    DEPENDS obrussa-kernel-tests
    USES_TERMINAL
    COMMENT "Nightly G10 Catch [g10] (not default ctest)"
  )
  add_custom_target(obrussa_kernel_nightly_G11
    COMMAND ${CMAKE_COMMAND} -E env
      "PATH=${OBRUSSA_OCCT_BIN_DIR};$ENV{PATH}"
      $<TARGET_FILE:obrussa-kernel-tests> "[bench]"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    DEPENDS obrussa-kernel-tests
    USES_TERMINAL
    COMMENT "Nightly G11 Catch [bench] (not default ctest)"
  )
else()
  add_custom_target(obrussa_kernel_nightly_G10
    COMMAND $<TARGET_FILE:obrussa-kernel-tests> "[g10]"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    DEPENDS obrussa-kernel-tests
    USES_TERMINAL
    COMMENT "Nightly G10 Catch [g10] (not default ctest)"
  )
  add_custom_target(obrussa_kernel_nightly_G11
    COMMAND $<TARGET_FILE:obrussa-kernel-tests> "[bench]"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    DEPENDS obrussa-kernel-tests
    USES_TERMINAL
    COMMENT "Nightly G11 Catch [bench] (not default ctest)"
  )
endif()
