# cmake/Modules/Packages/FRAGPROTEIN.cmake

message(STATUS "Loading FragProtein package configuration...")

find_package(CUDAToolkit REQUIRED)
find_package(Torch REQUIRED)

if(CUDAToolkit_FOUND)
	target_link_libraries(lammps PRIVATE CUDA::cudart)
    target_include_directories(lammps PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
endif()

if(Torch_FOUND)
    target_link_libraries(lammps PRIVATE torch)
    set_target_properties(lammps PROPERTIES CXX_STANDARD 17)
    set_target_properties(lammps PROPERTIES CXX_STANDARD_REQUIRED ON)
else()
    message(FATAL_ERROR "Torch package not found! Check CMAKE_PREFIX_PATH.")
endif()
