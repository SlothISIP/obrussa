if(NOT Qt6_FOUND)
  message(STATUS "Qt6 not found — skipping obrussa-cad.exe")
  return()
endif()

set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTORCC ON)

add_executable(obrussa-cad
  src/main.cpp
  src/mainwindow.cpp
  src/mainwindow_nl.cpp
  src/tour.cpp
  src/viewport.cpp
  src/kernel_host.cpp
  src/llm_client.cpp
  src/entity_label.cpp
  src/icons.cpp
  src/model_tree.cpp
)
target_include_directories(obrussa-cad PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(obrussa-cad PRIVATE
  Qt6::Core Qt6::Gui Qt6::Widgets Qt6::OpenGL Qt6::OpenGLWidgets Qt6::Network
  obrussa_types
  opengl32
)
add_dependencies(obrussa-cad obrussa-kernel)
target_compile_definitions(obrussa-cad PRIVATE
  OBRUSSA_PACKS_DIR="${CMAKE_SOURCE_DIR}/packs"
  OBRUSSA_KERNEL_EXE="$<TARGET_FILE:obrussa-kernel>"
  OBRUSSA_BUILD_DIR="${CMAKE_BINARY_DIR}"
)
# UI talks to obrussa-kernel.exe over IPC. Types via obrussa_types (headers + json/ipc client). No obrussa_kernel.
# conda-forge Qt: windeployqt can't find qconfig.pri — run_obrussa_cad.bat sets PATH + QT_PLUGIN_PATH.
# Dist zip uses windeployqt6 --qtpaths (below). Dev still uses run_obrussa_cad.bat.

install(TARGETS obrussa-cad obrussa-kernel RUNTIME DESTINATION .)
install(DIRECTORY ${CMAKE_SOURCE_DIR}/packs/ DESTINATION packs
        FILES_MATCHING PATTERN "*.json")
if(OBRUSSA_OCCT_RESOURCE_DIR)
  install(DIRECTORY ${OBRUSSA_OCCT_RESOURCE_DIR}/ DESTINATION resources)
endif()

get_filename_component(_qt_bin_dir "${Qt6_DIR}/../../../bin" ABSOLUTE)
find_program(OBRUSSA_QTPATHS   NAMES qtpaths6     HINTS ${_qt_bin_dir} ${OBRUSSA_OCCT_BIN_DIR})
find_program(OBRUSSA_WINDEPLOY NAMES windeployqt6 HINTS ${_qt_bin_dir} ${OBRUSSA_OCCT_BIN_DIR})
if(NOT OBRUSSA_WINDEPLOY OR NOT OBRUSSA_QTPATHS)
  message(FATAL_ERROR "windeployqt6/qtpaths6 not found (needed to install a portable tree)")
endif()

install(CODE "
  execute_process(COMMAND
    \"${OBRUSSA_WINDEPLOY}\" --qtpaths \"${OBRUSSA_QTPATHS}\"
    --release --no-translations --no-system-d3d-compiler --no-opengl-sw
    \"\${CMAKE_INSTALL_PREFIX}/obrussa-cad.exe\"
    RESULT_VARIABLE _wd)
  if(NOT _wd EQUAL 0)
    message(FATAL_ERROR \"windeployqt6 failed: \${_wd}\")
  endif()
")

install(CODE "
  file(GET_RUNTIME_DEPENDENCIES
    EXECUTABLES \"\${CMAKE_INSTALL_PREFIX}/obrussa-cad.exe\"
                \"\${CMAKE_INSTALL_PREFIX}/obrussa-kernel.exe\"
    RESOLVED_DEPENDENCIES_VAR   _res
    UNRESOLVED_DEPENDENCIES_VAR _unres
    DIRECTORIES \"${OBRUSSA_OCCT_BIN_DIR}\"
    PRE_EXCLUDE_REGEXES  \"api-ms-\" \"ext-ms-\"
    POST_EXCLUDE_REGEXES \".*[Ss]ystem32.*\")
  file(INSTALL DESTINATION \"\${CMAKE_INSTALL_PREFIX}\"
       TYPE SHARED_LIBRARY FOLLOW_SYMLINK_CHAIN FILES \${_res})
  foreach(u IN LISTS _unres)
    message(WARNING \"unresolved runtime dep: \${u}\")
  endforeach()
")

