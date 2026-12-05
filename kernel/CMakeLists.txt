# json + document DTOs + IPC client. No solver, OCCT, sqlite. UI links this only.
add_library(obrussa_types STATIC
  src/json.cpp
  src/rule_pack.cpp
  src/document.cpp
  src/ipc_client.cpp
  src/nl_command.cpp
  src/nl_llm.cpp
)
target_include_directories(obrussa_types PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
if(WIN32)
  target_link_libraries(obrussa_types PUBLIC ws2_32)
endif()

set(OBRUSSA_KERNEL_SRC
  src/ulid.cpp
  src/session.cpp
  src/store.cpp
  src/geom.cpp
  src/occupancy.cpp
  src/verifier.cpp
  src/solver.cpp
  src/construct.cpp
  src/clip_bound.cpp
  src/ranker.cpp
  src/traynet.cpp
  src/pipenet.cpp
  src/occ_bridge.cpp
  src/demo_ui.cpp
  src/ipc.cpp
)

add_library(obrussa_kernel STATIC ${OBRUSSA_KERNEL_SRC})
target_include_directories(obrussa_kernel PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(obrussa_kernel PUBLIC obrussa_types ${OBRUSSA_SQLITE})
target_compile_definitions(obrussa_kernel PUBLIC OBRUSSA_PACKS_DIR="${CMAKE_SOURCE_DIR}/packs")
target_compile_definitions(obrussa_kernel PUBLIC OBRUSSA_SPLIT_FILE="${CMAKE_SOURCE_DIR}/bench/split.v1.json")

if(OBRUSSA_OCCT_FOUND)
  target_compile_definitions(obrussa_kernel PUBLIC OBRUSSA_HAS_OCCT=1)
  if(OBRUSSA_OCCT_RESOURCE_DIR)
    target_compile_definitions(obrussa_kernel PUBLIC OBRUSSA_OCCT_RESOURCES="${OBRUSSA_OCCT_RESOURCE_DIR}")
  endif()
  if(OBRUSSA_OCCT_INCLUDE_DIRS)
    target_include_directories(obrussa_kernel PUBLIC ${OBRUSSA_OCCT_INCLUDE_DIRS})
  endif()
  if(OBRUSSA_OCCT_LIBRARIES)
    target_link_libraries(obrussa_kernel PUBLIC ${OBRUSSA_OCCT_LIBRARIES})
  endif()
endif()

if(WIN32)
  target_link_libraries(obrussa_kernel PUBLIC ws2_32)
endif()

add_executable(obrussa-kernel src/kernel_server.cpp)
target_link_libraries(obrussa-kernel PRIVATE obrussa_kernel)
target_compile_definitions(obrussa-kernel PRIVATE OBRUSSA_PACKS_DIR="${CMAKE_SOURCE_DIR}/packs")
