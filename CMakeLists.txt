cmake_minimum_required(VERSION 3.18)

project(uniraster LANGUAGES CXX)
set(UNIRASTER_NATIVE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/uniraster/_csrc)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(APPLE)
  enable_language(OBJCXX)
  add_library(uniraster_metal SHARED
    ${UNIRASTER_NATIVE_DIR}/splitspace_metal.mm
  )
  target_include_directories(uniraster_metal PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc
  )
  target_compile_options(uniraster_metal PRIVATE -fobjc-arc -O3)
  target_link_libraries(uniraster_metal PRIVATE
    "-framework Foundation"
    "-framework Metal"
  )
  set_target_properties(uniraster_metal PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    OUTPUT_NAME "uniraster_metal"
  )
  install(TARGETS uniraster_metal
    LIBRARY DESTINATION uniraster/_bin
  )
  install(FILES
    ${UNIRASTER_NATIVE_DIR}/splitspace_kernels.metal
    ${UNIRASTER_NATIVE_DIR}/splitspace_metal.h
    ${UNIRASTER_NATIVE_DIR}/splitspace_metal.mm
    DESTINATION uniraster/_csrc
  )
else()
  enable_language(CUDA)
  # Default to NVIDIA Ampere, Ada Lovelace, and Hopper.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "80;86;89;90")
  endif()
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  add_library(uniraster_cuda SHARED
    ${UNIRASTER_NATIVE_DIR}/splitspace_kernels.cu
  )
  target_include_directories(uniraster_cuda PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc
  )
  target_compile_definitions(uniraster_cuda PRIVATE UNIRASTER_EXPORTS=1)
  target_compile_options(uniraster_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -O3>
  )
  set_target_properties(uniraster_cuda PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CUDA_RUNTIME_LIBRARY Static
    OUTPUT_NAME "uniraster_cuda"
  )
  install(TARGETS uniraster_cuda
    LIBRARY DESTINATION uniraster/_bin
    RUNTIME DESTINATION uniraster/_bin
  )
endif()
