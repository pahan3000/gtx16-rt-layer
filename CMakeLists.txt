cmake_minimum_required(VERSION 3.20)
project(gtx16_rt_layer CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# No Visual C++ runtime install needed on the user's PC.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

# Use installed Vulkan headers if present, else download a fixed version.
find_package(VulkanHeaders CONFIG QUIET)
if(NOT VulkanHeaders_FOUND)
    find_path(VK_INC vulkan/vk_layer.h)
    if(VK_INC)
        add_library(vk_headers INTERFACE)
        target_include_directories(vk_headers INTERFACE ${VK_INC})
        add_library(Vulkan::Headers ALIAS vk_headers)
    else()
        include(FetchContent)
        FetchContent_Declare(VulkanHeaders
            GIT_REPOSITORY https://github.com/KhronosGroup/Vulkan-Headers.git
            GIT_TAG v1.4.350
            GIT_SHALLOW TRUE)
        FetchContent_MakeAvailable(VulkanHeaders)
    endif()
endif()

add_library(gtx16_layer SHARED src/layer.cpp src/rayquery.cpp src/capture.cpp src/crumbs.cpp src/driver_rt.cpp src/shader_store.cpp src/stages.cpp src/vram.cpp)
target_link_libraries(gtx16_layer PRIVATE Vulkan::Headers)
if(WIN32)
    target_sources(gtx16_layer PRIVATE src/gtx16_layer.def)
    target_link_libraries(gtx16_layer PRIVATE psapi)
endif()

add_executable(gtx16_test src/test.cpp)
target_link_libraries(gtx16_test PRIVATE Vulkan::Headers ${CMAKE_DL_LIBS})

if(WIN32)
    add_executable(gtx16_dx12test src/dx12test.cpp)
    target_link_libraries(gtx16_dx12test PRIVATE dxgi dxguid)
    if(MINGW)
        target_link_options(gtx16_dx12test PRIVATE -static -municode)
    endif()
endif()

if(MINGW)
    target_link_options(gtx16_layer PRIVATE -static)
    target_link_options(gtx16_test PRIVATE -static)
    set_target_properties(gtx16_layer PROPERTIES PREFIX "")
endif()

# The manifest tells the Vulkan loader where the layer is.
if(WIN32)
    set(LAYER_PATH ".\\\\gtx16_layer.dll")
else()
    set(LAYER_PATH "./libgtx16_layer.so")
endif()
configure_file(src/gtx16_layer.json.in gtx16_layer.json.gen @ONLY)
add_custom_command(TARGET gtx16_layer POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy
        ${CMAKE_BINARY_DIR}/gtx16_layer.json.gen
        $<TARGET_FILE_DIR:gtx16_layer>/gtx16_layer.json)
