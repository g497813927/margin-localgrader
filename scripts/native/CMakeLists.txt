cmake_minimum_required(VERSION 3.18)
project(margin_startlux_prefix LANGUAGES C CXX)

# Use the development files from the user's installed llama.cpp. Configuration
# fails locally when they are unavailable. No repositories or packages are fetched.
find_package(llama CONFIG REQUIRED)
add_library(startlux_prefix SHARED startlux_prefix.cpp)
target_compile_features(startlux_prefix PRIVATE cxx_std_17)
target_link_libraries(startlux_prefix PRIVATE llama)
set_target_properties(startlux_prefix PROPERTIES CXX_VISIBILITY_PRESET hidden)
