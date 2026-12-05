cmake_minimum_required(VERSION 3.24)
project(obrussa LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
  add_compile_options(/utf-8 /W3 /EHsc /bigobj /MP /arch:AVX2)
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

if(DEFINED ENV{USERPROFILE})
  file(TO_CMAKE_PATH "$ENV{USERPROFILE}/miniconda3/Library" _conda_qt)
  if(EXISTS "${_conda_qt}/lib/cmake/Qt6/Qt6Config.cmake")
    list(PREPEND CMAKE_PREFIX_PATH "${_conda_qt}")
  endif()
endif()

# --- sqlite: vcpkg if present, else vendored amalgamation ---
find_package(unofficial-sqlite3 CONFIG QUIET)
if(unofficial-sqlite3_FOUND)
  set(OBRUSSA_SQLITE unofficial::sqlite3::sqlite3)
else()
  add_library(obrussa_sqlite STATIC third_party/sqlite/sqlite3.c)
  target_include_directories(obrussa_sqlite PUBLIC third_party/sqlite)
  target_compile_definitions(obrussa_sqlite PUBLIC SQLITE_THREADSAFE=1 SQLITE_DQS=0 SQLITE_OMIT_LOAD_EXTENSION)
  set_target_properties(obrussa_sqlite PROPERTIES LINKER_LANGUAGE C)
  set(OBRUSSA_SQLITE obrussa_sqlite)
endif()

include(FindOcct)

option(OBRUSSA_REQUIRE_OCCT "Fail configure when OCCT is missing (CI)" OFF)
if(OBRUSSA_REQUIRE_OCCT AND NOT OBRUSSA_OCCT_FOUND)
  message(FATAL_ERROR
    "OCCT not found and OBRUSSA_REQUIRE_OCCT=ON. CMAKE_PREFIX_PATH=${CMAKE_PREFIX_PATH}")
endif()

find_package(Qt6 QUIET COMPONENTS Core Gui Widgets OpenGL OpenGLWidgets Network)
message(STATUS "obrussa host: vCPUs=$ENV{NUMBER_OF_PROCESSORS} AVX2 Qt6=${Qt6_FOUND} OCCT=${OBRUSSA_OCCT_FOUND}")

add_subdirectory(kernel)
add_subdirectory(ui)

enable_testing()
add_subdirectory(tests)

# M0 gate: obrussa-kernel-tests links
add_custom_target(m0_hello ALL DEPENDS obrussa-kernel-tests)

add_custom_target(dist
  COMMAND ${CMAKE_COMMAND} -E rm -rf  ${CMAKE_SOURCE_DIR}/dist/obrussa-win64
  COMMAND ${CMAKE_COMMAND} --install ${CMAKE_BINARY_DIR}
          --prefix ${CMAKE_SOURCE_DIR}/dist/obrussa-win64
  COMMAND ${CMAKE_COMMAND} -E chdir ${CMAKE_SOURCE_DIR}/dist
          ${CMAKE_COMMAND} -E tar cf obrussa-win64.zip --format=zip obrussa-win64
  DEPENDS obrussa-cad obrussa-kernel
  COMMENT "dist/obrussa-win64.zip")

