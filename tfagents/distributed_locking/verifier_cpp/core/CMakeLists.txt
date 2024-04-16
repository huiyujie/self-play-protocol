project(selfpp CXX)
cmake_minimum_required(VERSION 3.10)

# Build shared library by default
option(SELFPP_BUILD_SHARED "Build ${PROJECT_NAME} as a shared library" ON)

if (${SELFPP_BUILD_SHARED})
    set(build_library_type SHARED)
else()
    set(build_library_type STATIC)
endif()

find_package(Z3
  REQUIRED
)

################################################################################
# Z3 C++ API bindings require C++17
################################################################################
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

message(STATUS "Z3_FOUND: ${Z3_FOUND}")
message(STATUS "Found Z3 ${Z3_VERSION_STRING}")
message(STATUS "Z3_DIR: ${Z3_DIR}")

add_library(${PROJECT_NAME} ${build_library_type}
  ${CMAKE_CURRENT_SOURCE_DIR}/src/verifier.cpp
)
target_include_directories(${PROJECT_NAME} 
  PRIVATE ${Z3_CXX_INCLUDE_DIRS}
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(${PROJECT_NAME} PRIVATE ${Z3_LIBRARIES})
target_compile_options(${PROJECT_NAME} PRIVATE ${Z3_COMPONENT_CXX_FLAGS})
set_target_properties(${PROJECT_NAME} PROPERTIES VERSION "1.0.0" SOVERSION "1")


add_executable(verify_dl
  ${CMAKE_CURRENT_SOURCE_DIR}/src/verifier.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/verify_dl.cpp
)
target_include_directories(verify_dl
  PRIVATE ${Z3_CXX_INCLUDE_DIRS}
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(verify_dl PRIVATE ${Z3_LIBRARIES})
target_compile_options(verify_dl PRIVATE ${Z3_COMPONENT_CXX_FLAGS})
