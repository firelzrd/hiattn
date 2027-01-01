# Muse Glimmer 1.5 30B, served from Meta's packed INT4 safetensors directory.

# Host side: configuration, weight binding, text formats.
gufo_extension_target(
  NAME gufo_muse_glimmer_core
  SOURCES
    chat_template.cpp
    config.cpp
    draft_policy.cpp
    draft_weights.cpp
    output_stream.cpp
    pretokenizer.cpp
    probe.cpp
    tensor_files.cpp
    tokenizer.cpp
    unicode.cpp
    unicode_tables.cpp
    vision/geometry.cpp
    vision/prompt.cpp
    vision/resize.cpp
    vision/weights.cpp
    weights.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_ext_core
)
if(TARGET gufo_muse_glimmer_core)
  target_include_directories(gufo_muse_glimmer_core PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>")
endif()

# Device side.
gufo_extension_target(
  NAME gufo_muse_glimmer_hip
  SOURCES cache_adapter.cpp engine.cpp hip/device_model.cpp
    hip/draft_model.cpp hip/drafter.cpp hip/executor.cpp hip/hia.cpp
    hip/kv_pool.cpp runner.cpp vision/encoder.cpp
  LINK_LIBRARIES gufo_muse_glimmer_core gufo_ext_runtime gufo_ext_core
    gufo_ext_cache gufo_ext_hip
)
if(TARGET gufo_muse_glimmer_hip)
  # A projection's rows must round the same at every batch width, so it keeps
  # strict floating-point semantics. The INT8 codes and the KV grid divide, so
  # the division and the square root are named as correctly rounded: that is
  # clang's default, and the CPU reference depends on it. clang-cl ignores
  # these options without the prefix.
  gufo_extension_hip_sources(gufo_muse_glimmer_hip
    SOURCES hip/attention.hip.cpp hip/draft_layers.hip.cpp
      hip/ggml_gemv.hip.cpp hip/layers.hip.cpp
      hip/packed_gemm.hip.cpp hip/packed_gemv.hip.cpp hip/state_copy.hip.cpp
      vision/kernels.hip.cpp
    OPTIONS ${GUFO_CLANG_OPTION}-O3 ${GUFO_CLANG_OPTION}-fno-fast-math
      ${GUFO_CLANG_OPTION}-ffp-contract=off
      ${GUFO_CLANG_OPTION}-fhip-fp32-correctly-rounded-divide-sqrt
      -Wno-unused-command-line-argument)
  target_include_directories(gufo_muse_glimmer_hip PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>")
endif()

# Registration. Without HIP the provider recognizes the model but has no
# runner.
gufo_extension_target(
  NAME gufo_muse_glimmer
  SOURCES extension.cpp
  LINK_LIBRARIES gufo_muse_glimmer_core gufo_ext_runtime gufo_ext_core
)
if(TARGET gufo_muse_glimmer AND TARGET gufo_muse_glimmer_hip)
  target_link_libraries(gufo_muse_glimmer PRIVATE gufo_muse_glimmer_hip)
  target_compile_definitions(gufo_muse_glimmer PRIVATE MUSE_GLIMMER_HIP)
endif()

# The CPU oracle the GPU kernels are tested against; validation builds only.
# It keeps its own optimization flags in every configuration, because it is
# unusable without them.
gufo_extension_target(
  NAME gufo_muse_glimmer_reference
  SOURCES reference.cpp vision/reference.cpp
  LINK_LIBRARIES gufo_muse_glimmer_core gufo_ext_runtime
)
if(TARGET gufo_muse_glimmer_reference)
  target_compile_options(gufo_muse_glimmer_reference PRIVATE
    ${GUFO_CLANG_OPTION}-O3 -mavx2 -mfma -mf16c)
  if(MSVC)
    # CMake's package passes -Xclang, which Gufo does not accept from an
    # external extension. clang-cl names the runtime library in the object.
    target_compile_options(gufo_muse_glimmer_reference PRIVATE
      ${GUFO_CLANG_OPTION}-fopenmp)
  else()
    find_package(OpenMP REQUIRED)
    target_link_libraries(gufo_muse_glimmer_reference PRIVATE
      OpenMP::OpenMP_CXX)
  endif()
endif()

if(BUILD_TESTING AND NOT TARGET muse_glimmer_tests)
  add_custom_target(muse_glimmer_tests)
endif()

function(_muse_glimmer_test name)
  set(target muse_glimmer_${name}_test)
  gufo_extension_target(
    NAME ${target}
    SOURCES tests/${name}_test.cpp
    LINK_LIBRARIES ${ARGN} gufo_muse_glimmer_core gufo_ext_runtime)
  if(TARGET ${target})
    target_compile_definitions(${target} PRIVATE
      MUSE_GLIMMER_FIXTURES="${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures")
    add_test(NAME muse_glimmer.${name} COMMAND ${target})
    set_tests_properties(muse_glimmer.${name} PROPERTIES
      LABELS "muse_glimmer;cpu" SKIP_RETURN_CODE 77)
    add_dependencies(muse_glimmer_tests ${target})
  endif()
endfunction()

_muse_glimmer_test(chat_template)
_muse_glimmer_test(config)
_muse_glimmer_test(draft_policy)
_muse_glimmer_test(gguf gufo_muse_glimmer_reference)
_muse_glimmer_test(output_stream)
_muse_glimmer_test(tokenizer)
_muse_glimmer_test(vision)
_muse_glimmer_test(weights gufo_muse_glimmer_reference)
foreach(name IN ITEMS projection attention hia kv_pool executor session
    drafter vision_encoder gguf_gpu)
  _muse_glimmer_test(${name}
    gufo_muse_glimmer_hip gufo_muse_glimmer_reference gufo_ext_hip)
  if(TARGET muse_glimmer_${name}_test)
    set_tests_properties(muse_glimmer.${name} PROPERTIES
      LABELS "muse_glimmer;hip;gpu;gfx1151")
  endif()
endforeach()

# Compares the GPU with the oracle on the released weights, and times it.
gufo_extension_target(
  NAME muse_glimmer_gpu_probe
  SOURCES tests/gpu_probe.cpp
  LINK_LIBRARIES gufo_muse_glimmer_hip gufo_muse_glimmer_reference
    gufo_muse_glimmer_core gufo_ext_runtime gufo_ext_hip
)
if(TARGET muse_glimmer_gpu_probe)
  set_target_properties(muse_glimmer_gpu_probe PROPERTIES EXCLUDE_FROM_ALL TRUE)
endif()

# Measures the drafter on the released weights.
gufo_extension_target(
  NAME muse_glimmer_draft_probe
  SOURCES tests/draft_probe.cpp
  LINK_LIBRARIES gufo_muse_glimmer_hip gufo_muse_glimmer_reference
    gufo_muse_glimmer_core gufo_ext_runtime gufo_ext_hip
)
if(TARGET muse_glimmer_draft_probe)
  set_target_properties(muse_glimmer_draft_probe PROPERTIES
    EXCLUDE_FROM_ALL TRUE)
endif()

# Prints the oracle's logits for given token ids; see tools/compare_llama.py.
gufo_extension_target(
  NAME muse_glimmer_reference_probe
  SOURCES tests/reference_probe.cpp
  LINK_LIBRARIES gufo_muse_glimmer_reference gufo_muse_glimmer_core gufo_ext_runtime
)
if(TARGET muse_glimmer_reference_probe)
  set_target_properties(muse_glimmer_reference_probe PROPERTIES
    EXCLUDE_FROM_ALL TRUE)
endif()

install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  "${GUFO_EXTENSION_BUILD_ROOT}/LICENSES/inkling2-gufo.txt"
  DESTINATION share/licenses/gufo/extensions/muse_glimmer)

# Encodes an image file with the oracle or the GPU; see
# tools/compare_vision.py.
gufo_extension_target(
  NAME muse_glimmer_vision_probe
  SOURCES tests/vision_probe.cpp
  LINK_LIBRARIES gufo_muse_glimmer_hip gufo_muse_glimmer_reference
    gufo_muse_glimmer_core gufo_ext_runtime gufo_ext_hip
)
if(TARGET muse_glimmer_vision_probe)
  set_target_properties(muse_glimmer_vision_probe PROPERTIES
    EXCLUDE_FROM_ALL TRUE)
endif()
