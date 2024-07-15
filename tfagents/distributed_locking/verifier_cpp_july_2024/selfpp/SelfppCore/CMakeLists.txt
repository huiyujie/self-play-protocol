cmake_minimum_required(VERSION 3.16)

project(SelfppCore CXX)
set(PROJECT_NAMESPACE Selfpp)

# Build shared library by default
option(SELFPPCORE_BUILD_SHARED "Build ${PROJECT_NAME} as a shared library" ON)

if (${SELFPPCORE_BUILD_SHARED})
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

set(SelfppCore_INCLUDE_DIR ${Z3_CXX_INCLUDE_DIRS})

file(GLOB SELFPPCORE_H_FILES include/*.h)

# Source groups
set(SRC_FILES 
  "src/verifier.cpp"
)

add_library(${PROJECT_NAME} ${build_library_type} ${SRC_FILES})
add_library(${PROJECT_NAMESPACE}::${PROJECT_NAME} ALIAS ${PROJECT_NAME})
target_include_directories(${PROJECT_NAME} 
  PUBLIC ${Z3_CXX_INCLUDE_DIRS}
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(${PROJECT_NAME} PUBLIC ${Z3_LIBRARIES})
target_compile_options(${PROJECT_NAME} PUBLIC ${Z3_COMPONENT_CXX_FLAGS})
set_target_properties(${PROJECT_NAME} PROPERTIES VERSION "1.0.0" SOVERSION "1")


add_executable(verify_dl
  ${CMAKE_CURRENT_SOURCE_DIR}/src/verifier.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/WorkerThread.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/WorkerThreadPool.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/verify_dl.cpp
)
target_include_directories(verify_dl
  PRIVATE ${Z3_CXX_INCLUDE_DIRS}
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(verify_dl PRIVATE ${Z3_LIBRARIES} pthread)

target_compile_options(verify_dl PRIVATE ${Z3_COMPONENT_CXX_FLAGS})

# compilation tweaks
if (build_library_type STREQUAL SHARED)
    if (WIN32)
        target_compile_definitions(${PROJECT_NAME} PRIVATE SELFPPCORE_WINDLL_EXPORTS) # define for __declspec(dllexport)
        target_compile_definitions(${PROJECT_NAME} PUBLIC SELFPPCORE_WINDLL) # propagate define for __declspec(dllimport) to consumers
    endif()
endif()

if (build_library_type STREQUAL STATIC)
  set_property(TARGET ${PROJECT_NAME} PROPERTY POSITION_INDEPENDENT_CODE True)
endif()

# pybind11 used by PythonBindings turns on LTO by default
# if not turned off in CMAKE_INTERPROCEDURAL_OPTIMIZATION
# as of 20221217, on conda on mac, cmake's check_ipo_supported() can't be used
# but pybind11's own mechanism still turns on fat LTO, since that is available
# therefore fall back here to turn on fat lto for clang, gcc explicitly by default, consider it as a requirement
if(NOT DEFINED CMAKE_INTERPROCEDURAL_OPTIMIZATION OR CMAKE_INTERPROCEDURAL_OPTIMIZATION)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU")
        target_compile_options(${PROJECT_NAME} PRIVATE "-flto;-ffat-lto-objects")
        set_property(TARGET ${PROJECT_NAME} PROPERTY INTERPROCEDURAL_OPTIMIZATION False) # shadow
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_compile_options(${PROJECT_NAME} PRIVATE "-flto=full")
        set_property(TARGET ${PROJECT_NAME} PROPERTY INTERPROCEDURAL_OPTIMIZATION False) # shadow
    else() # otherwise enable it through he property
        set_property(TARGET ${PROJECT_NAME} PROPERTY INTERPROCEDURAL_OPTIMIZATION True)
    endif()
endif()

if (build_library_type STREQUAL SHARED)
    if(NOT WIN32)
        set_property(TARGET ${PROJECT_NAME} PROPERTY INTERFACE_LINK_LIBRARIES "")
        target_include_directories(${PROJECT_NAME} SYSTEM PUBLIC ${SelfppCore_INCLUDE_DIR})
    endif()
endif()


# install definitions
install(TARGETS ${PROJECT_NAME}
        DESTINATION lib/${PROJECT_NAME}
        COMPONENT ${PROJECT_NAME}
        )
install(FILES ${SELFPPCORE_H_FILES}
        DESTINATION include/${PROJECT_NAME}
        COMPONENT ${PROJECT_NAME}_Headers
        )
