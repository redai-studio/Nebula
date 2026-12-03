cmake_minimum_required(VERSION 3.26)
project(nebula_rowcut LANGUAGES CXX CUDA)

include(FetchContent)
find_package(Git REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_package(Torch REQUIRED)

# Build against the same FA3 and CUTLASS sources as the paired SGLang fork.
FetchContent_Declare(cutlass
    URL https://github.com/NVIDIA/cutlass/archive/57e3cfb47a2d9e0d46eb6335c3dc411498efa198.tar.gz
    URL_HASH SHA256=09237099a70f80bff1dc8bb80c843a674bb4fdcb46e43cc6993e711c5ca89bb5
    SOURCE_SUBDIR nebula-source-only)
FetchContent_Declare(fa3
    URL https://github.com/sgl-project/sgl-attn/archive/f89bc2306632d1ec5f97b014dded4254f5b4a907.tar.gz
    URL_HASH SHA256=418b5681584dc3efff496a1cab5ffd58d2728d89dcfe0ea16e6985d6ef35c68c
    SOURCE_SUBDIR nebula-source-only
    PATCH_COMMAND "${CMAKE_COMMAND}" -E env "GIT_CEILING_DIRECTORIES=<SOURCE_DIR>"
        "${GIT_EXECUTABLE}" apply "${CMAKE_CURRENT_SOURCE_DIR}/fa3-rowcut.patch"
        "${CMAKE_CURRENT_SOURCE_DIR}/fa3-packgqa-mask.patch")
FetchContent_MakeAvailable(cutlass fa3)

set(FA3_SOURCES
    "${fa3_SOURCE_DIR}/hopper/flash_api.cpp"
    "${fa3_SOURCE_DIR}/hopper/flash_prepare_scheduler.cu")
add_library(nebula_rowcut MODULE register.cc rowcut_fwd_sm90.cu ${FA3_SOURCES})
target_compile_definitions(nebula_rowcut PRIVATE SGL_FA3_ROWCUT_ONLY)

# Use the upstream paged BF16 dispatcher for the bitmap tail. Keeping the
# modules separate isolates the rowcut build's different Flash_fwd_params ABI.
set(FA3_INSTANTIATIONS "${fa3_SOURCE_DIR}/hopper/instantiations")
add_library(nebula_bitmap MODULE register_bitmap.cc ${FA3_SOURCES}
    "${FA3_INSTANTIATIONS}/flash_fwd_hdim128_bf16_sm90.cu"
    "${FA3_INSTANTIATIONS}/flash_fwd_hdim128_bf16_packgqa_sm90.cu"
    "${FA3_INSTANTIATIONS}/flash_fwd_hdim128_bf16_paged_sm90.cu")
target_compile_definitions(nebula_bitmap PRIVATE FLASHATTENTION_DISABLE_FP8)

foreach(target IN ITEMS nebula_rowcut nebula_bitmap)
    set_target_properties(${target} PROPERTIES
        PREFIX "" CXX_STANDARD 20 CUDA_STANDARD 20 CUDA_ARCHITECTURES OFF
        CXX_VISIBILITY_PRESET hidden CUDA_VISIBILITY_PRESET hidden)
    target_include_directories(${target} PRIVATE
        "${fa3_SOURCE_DIR}/hopper"
        "${cutlass_SOURCE_DIR}/include"
        "${cutlass_SOURCE_DIR}/tools/util/include")
    target_link_libraries(${target} PRIVATE ${TORCH_LIBRARIES} CUDA::cuda_driver CUDA::cudart)
    target_compile_definitions(${target} PRIVATE
        NDEBUG CUTLASS_VERSIONS_GENERATED CUTE_USE_PACKED_TUPLE=1
        CUTLASS_ENABLE_TENSOR_CORE_MMA=1 CUTLASS_TEST_LEVEL=0
        CUTLASS_TEST_ENABLE_CACHED_RESULTS=1 CUTLASS_DEBUG_TRACE_LEVEL=0
        CUTLASS_ENABLE_GDC_FOR_SM90 CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED
        FLASHATTENTION_VARLEN_ONLY FLASHATTENTION_DISABLE_SM8x
        FLASHATTENTION_DISABLE_BACKWARD FLASHATTENTION_DISABLE_DROPOUT FLASHATTENTION_DISABLE_UNEVEN_K
        FLASHATTENTION_DISABLE_FP16 FLASHATTENTION_DISABLE_SOFTCAP FLASHATTENTION_DISABLE_SPLIT
        FLASHATTENTION_DISABLE_APPENDKV FLASHATTENTION_DISABLE_LOCAL
        FLASHATTENTION_DISABLE_HDIM64 FLASHATTENTION_DISABLE_HDIM96
        FLASHATTENTION_DISABLE_HDIM192 FLASHATTENTION_DISABLE_HDIM256)
    target_compile_options(${target} PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:-gencode=arch=compute_90a,code=sm_90a;--expt-relaxed-constexpr;--expt-extended-lambda;--use_fast_math;-Xcompiler=-fvisibility=hidden;-Xcompiler=-fno-strict-aliasing>")
    install(TARGETS ${target} LIBRARY DESTINATION "." COMPONENT ${target})
endforeach()
