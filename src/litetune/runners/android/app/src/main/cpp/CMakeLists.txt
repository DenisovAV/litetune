cmake_minimum_required(VERSION 3.22.1)
project(litetune_runner_capi CXX)
# libLiteRtLm.so is opened by the shim with RTLD_GLOBAL, not linked: the accelerator and
# dispatch code resolve LiteRt* through dlsym(RTLD_DEFAULT), as in the measured harnesses.
add_library(litetune_runner_capi SHARED capi_shim.cpp llm_shim.cpp)
target_compile_features(litetune_runner_capi PRIVATE cxx_std_17)
target_link_libraries(litetune_runner_capi log dl)
