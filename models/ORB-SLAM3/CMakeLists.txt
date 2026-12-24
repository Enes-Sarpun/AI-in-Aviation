cmake_minimum_required(VERSION 3.10)
project(sahin_gozu_slam CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV 4 REQUIRED)

# Ön işleme testleri: ORB-SLAM3 kurulu olmadan da derlenir
enable_testing()
add_executable(test_preprocessing tests/test_preprocessing.cc)
target_include_directories(test_preprocessing PRIVATE include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(test_preprocessing ${OpenCV_LIBS})
add_test(NAME preprocessing COMMAND test_preprocessing)

# Ana program: scripts/setup.sh ORB-SLAM3'ü third_party altına kurar
set(ORB_SLAM3_ROOT "${CMAKE_SOURCE_DIR}/third_party/ORB_SLAM3" CACHE PATH "ORB-SLAM3 klasörü")
if(EXISTS "${ORB_SLAM3_ROOT}/lib/libORB_SLAM3.so")
  find_package(Eigen3 REQUIRED)
  find_package(Pangolin REQUIRED)
  add_executable(mono_teknofest src/mono_teknofest.cc)
  target_include_directories(mono_teknofest PRIVATE include
    ${ORB_SLAM3_ROOT} ${ORB_SLAM3_ROOT}/include ${ORB_SLAM3_ROOT}/include/CameraModels
    ${ORB_SLAM3_ROOT}/Thirdparty/Sophus ${EIGEN3_INCLUDE_DIR}
    ${OpenCV_INCLUDE_DIRS} ${Pangolin_INCLUDE_DIRS})
  target_link_libraries(mono_teknofest ${OpenCV_LIBS} ${Pangolin_LIBRARIES}
    ${ORB_SLAM3_ROOT}/lib/libORB_SLAM3.so
    ${ORB_SLAM3_ROOT}/Thirdparty/DBoW2/lib/libDBoW2.so
    ${ORB_SLAM3_ROOT}/Thirdparty/g2o/lib/libg2o.so
    boost_serialization crypto)
else()
  message(STATUS "ORB-SLAM3 bulunamadı (${ORB_SLAM3_ROOT}); yalnızca testler derlenecek.")
endif()
