cmake_minimum_required(VERSION 3.10)

project(DST-ASG-PointCloud)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED TRUE)

# 寻找 OpenMP 支持
find_package(OpenMP REQUIRED)
if(OPENMP_FOUND)
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
endif()

# 寻找 PCL 库 (包含所需的所有模块)
find_package(PCL 1.8 REQUIRED COMPONENTS common io filters kdtree surface features octree visualization)
include_directories(${PCL_INCLUDE_DIRS})
link_directories(${PCL_LIBRARY_DIRS})
add_definitions(${PCL_DEFINITIONS})

# 1. 动态统计阈值与KDE滤波
add_executable(dynamic_filter src/dynamic_statistical_kde_filter.cpp)
target_link_libraries(dynamic_filter ${PCL_LIBRARIES} OpenMP::OpenMP_CXX)

# 2. 自适应空间网格降采样
add_executable(adaptive_downsample src/adaptive_spatial_grid_downsampling.cpp)
target_link_libraries(adaptive_downsample ${PCL_LIBRARIES} OpenMP::OpenMP_CXX)

# 3. 去噪算法评估
add_executable(eval_denoising src/denoising_evaluation.cpp)
target_link_libraries(eval_denoising ${PCL_LIBRARIES} OpenMP::OpenMP_CXX)

# 4. 降采样算法评估
add_executable(eval_downsampling src/downsampling_evaluation.cpp)
target_link_libraries(eval_downsampling ${PCL_LIBRARIES} OpenMP::OpenMP_CXX)