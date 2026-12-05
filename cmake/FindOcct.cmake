# FindOcct.cmake — conda .deps/occt first; link STEP toolkits, skip TKIVtk/VTK.
set(OBRUSSA_OCCT_FOUND FALSE)
set(OBRUSSA_OCCT_LIBRARIES "")
set(OBRUSSA_OCCT_INCLUDE_DIRS "")
set(OBRUSSA_OCCT_BIN_DIR "")
set(OBRUSSA_OCCT_RESOURCE_DIR "")

set(_occt_prefix "${CMAKE_SOURCE_DIR}/.deps/occt/Library")
if(EXISTS "${_occt_prefix}/lib/cmake/opencascade/OpenCASCADEConfig.cmake")
  set(OpenCASCADE_DIR "${_occt_prefix}/lib/cmake/opencascade" CACHE PATH "OpenCASCADE config" FORCE)
  list(PREPEND CMAKE_PREFIX_PATH "${_occt_prefix}")
endif()

# All modules so DataExchange can see TKV3d/TKCAF; we still skip linking TKIVtk.
find_package(OpenCASCADE CONFIG QUIET)
if(NOT OpenCASCADE_FOUND)
  message(STATUS "OpenCASCADE find failed: ${OpenCASCADE_NOTFOUND_MESSAGE}")
endif()

if(OpenCASCADE_FOUND)
  set(OBRUSSA_OCCT_FOUND TRUE)
  set(OBRUSSA_OCCT_INCLUDE_DIRS ${OpenCASCADE_INCLUDE_DIR})
  set(OBRUSSA_OCCT_BIN_DIR ${OpenCASCADE_BINARY_DIR})
  file(TO_CMAKE_PATH "${OpenCASCADE_RESOURCE_DIR}" OBRUSSA_OCCT_RESOURCE_DIR)
  foreach(_t IN ITEMS
      TKernel TKMath TKG2d TKG3d TKGeomBase TKBRep TKGeomAlgo TKTopAlgo
      TKPrim TKBO TKBool TKShHealing TKFillet TKOffset TKMesh TKHLR
      TKService TKV3d
      TKCDF TKLCAF TKCAF TKVCAF TKXCAF
      TKDE TKXSBase TKDESTEP)
    if(TARGET ${_t})
      list(APPEND OBRUSSA_OCCT_LIBRARIES ${_t})
    endif()
  endforeach()
  message(STATUS "OCCT ${OpenCASCADE_MAJOR_VERSION}.${OpenCASCADE_MINOR_VERSION}.${OpenCASCADE_MAINTENANCE_VERSION}")
else()
  message(STATUS "OCCT not found — OccBridge compiles as a stub (primitives/tess still work)")
endif()
