cmake_minimum_required(VERSION 3.10)
project(AlphaZeroEngine)
include_directories(cpp/include)
set(CMAKE_CXX_STANDARD 17)

# 1. Setup ONNX Runtime Paths
set(ONNX_ROOT "${CMAKE_SOURCE_DIR}/lib/onnxruntime")
include_directories("${ONNX_ROOT}/include")
link_directories("${ONNX_ROOT}/lib")

# 2. Add Source Files
file(GLOB SOURCES "cpp/src/*.cpp")

# 3. Create Executable
add_executable(AlphaZeroBot ${SOURCES})

# 4. Link Libraries
# On Windows, we link against onnxruntime.lib
target_link_libraries(AlphaZeroBot onnxruntime)

# 5. Post-Build Command (Windows Only)
# This copies the DLL file next to your .exe so it can run
add_custom_command(TARGET AlphaZeroBot POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${ONNX_ROOT}/lib/onnxruntime.dll"
    "$<TARGET_FILE_DIR:AlphaZeroBot>"
)