cmake_minimum_required(VERSION 3.16)

project(SelfppPythonBindings CXX)
set(PROJECT_NAMESPACE Selfpp)


# Import pybind11
set(PYBIND11_FINDPYTHON ON)
add_subdirectory(pybind11)


# Source groups
set(SRC_FILES 
  "src/verifier.cppwg.cpp"
  "src/main.cpp"
)

# Python module target
pybind11_add_module(${PROJECT_NAME} MODULE ${SRC_FILES})
set(PY_MODULE_NAME selfpp)
set_target_properties(${PROJECT_NAME} PROPERTIES OUTPUT_NAME ${PY_MODULE_NAME})

# Include dir
target_include_directories(${PROJECT_NAME} PRIVATE ${PROJECT_SOURCE_DIR}/include)

# Import SelfppCore from parent dir when not building from global project
if(NOT TARGET ${PROJECT_NAMESPACE}::SelfppCore)
    add_subdirectory(${PROJECT_SOURCE_DIR}/../SelfppCore ${PROJECT_BINARY_DIR}/SelfppCore)
endif()

# Dependency: SelfppCore
target_link_libraries(${PROJECT_NAME} PRIVATE ${PROJECT_NAMESPACE}::SelfppCore)


# install definitions
install(TARGETS ${PROJECT_NAME}
        DESTINATION lib/${PROJECT_NAME}
        COMPONENT ${PROJECT_NAME}
        )

# set install rpaths to origin if SelfppCore is built as a shared lib
# in this case SelfppCore is expected to be copied into the SelfppCorePythonBindings install dir post-install
# get_property(SelfppCoreCore_TARGET_TYPE TARGET SelfppCore PROPERTY TYPE)
# if (${SelfppCore_TARGET_TYPE} STREQUAL SHARED_LIBRARY)
#     if(NOT CMAKE_INSTALL_RPATH)
#         if(NOT APPLE)
#             set_target_properties(${PROJECT_NAME} PROPERTIES INSTALL_RPATH "$ORIGIN")
#         endif()
#         if(APPLE)
#             set_target_properties(${PROJECT_NAME} PROPERTIES INSTALL_RPATH "@loader_path") # TODO
#         endif()
#     endif()
# endif()
