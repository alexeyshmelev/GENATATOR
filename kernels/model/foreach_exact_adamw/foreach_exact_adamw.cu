// One FP32 dense-contiguous AdamW proof against Torch 2.5.1 foreach primitives.
// CPU steps, Python-double corrections, grouping and version metadata stay in
// the Python adapter. Explicit RN boundaries match the separate native kernels.
#include <cuda_runtime.h>
#include <cstdint>
#include <algorithm>

namespace {
constexpr int TENSORS = 36, BLOCKS = 320, CHUNK = 65536, THREADS = 512;
struct TensorDescriptor {
  float* parameter;
  float const* gradient;
  float* first;
  float* second;
  std::int64_t length;
  float correction2_sqrt;
  float negative_step;
};
struct Constants {
  float decay;
  float lerp_weight;
  float beta2;
  float second_weight;
  float epsilon;
  int apply_decay;
};
struct Batch {
  TensorDescriptor tensors[TENSORS];
  std::uint8_t block_tensor[BLOCKS];
  std::uint32_t block_chunk[BLOCKS];
  int blocks;
  Constants constants;
};
static_assert(sizeof(TensorDescriptor) == 48, "Python descriptor ABI mismatch");
static_assert(sizeof(Constants) == 24, "Python constants ABI mismatch");
static_assert(sizeof(Batch) <= 4096, "Keep foreach-sized by-value metadata");

__device__ __forceinline__ void update(
    float& p, float g, float& m, float& v,
    float correction, float negative_step, Constants const& constants) {
  float decayed = constants.apply_decay ? __fmul_rn(p, constants.decay) : p;
  float difference = __fsub_rn(g, m);
  float next_first = __fmaf_rn(constants.lerp_weight, difference, m);
  float old_second_decay = __fmul_rn(v, constants.beta2);
  float gradient_square = __fmul_rn(g, g);
  float next_second = __fmaf_rn(constants.second_weight, gradient_square, old_second_decay);
  float root = __fsqrt_rn(next_second);
  float corrected_root = __fdiv_rn(root, correction);
  float denominator = __fadd_rn(corrected_root, constants.epsilon);
  float ratio = __fdiv_rn(next_first, denominator);
  p = __fmaf_rn(negative_step, ratio, decayed);
  m = next_first;
  v = next_second;
}

__global__ void foreach_exact_adamw(Batch batch) {
  auto const& descriptor = batch.tensors[batch.block_tensor[blockIdx.x]];
  auto offset = std::int64_t(batch.block_chunk[blockIdx.x]) * CHUNK;
  auto remaining = descriptor.length - offset;
  int count = int(remaining < CHUNK ? remaining : CHUNK);
  float* p = descriptor.parameter + offset;
  float const* g = descriptor.gradient + offset;
  float* m = descriptor.first + offset;
  float* v = descriptor.second + offset;
  bool aligned = ((reinterpret_cast<std::uintptr_t>(p) |
                   reinterpret_cast<std::uintptr_t>(g) |
                   reinterpret_cast<std::uintptr_t>(m) |
                   reinterpret_cast<std::uintptr_t>(v)) & 15) == 0;
  if (aligned && count % 4 == 0) {
    for (int i = threadIdx.x; i * 4 < count; i += blockDim.x) {
      float4 pv = reinterpret_cast<float4*>(p)[i];
      float4 gv = reinterpret_cast<float4 const*>(g)[i];
      float4 mv = reinterpret_cast<float4*>(m)[i];
      float4 vv = reinterpret_cast<float4*>(v)[i];
      update(pv.x, gv.x, mv.x, vv.x, descriptor.correction2_sqrt, descriptor.negative_step, batch.constants);
      update(pv.y, gv.y, mv.y, vv.y, descriptor.correction2_sqrt, descriptor.negative_step, batch.constants);
      update(pv.z, gv.z, mv.z, vv.z, descriptor.correction2_sqrt, descriptor.negative_step, batch.constants);
      update(pv.w, gv.w, mv.w, vv.w, descriptor.correction2_sqrt, descriptor.negative_step, batch.constants);
      reinterpret_cast<float4*>(p)[i] = pv;
      reinterpret_cast<float4*>(m)[i] = mv;
      reinterpret_cast<float4*>(v)[i] = vv;
    }
  } else {
    for (int base = 0; base < count; base += blockDim.x * 4) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        int i = base + threadIdx.x + j * blockDim.x;
        if (i < count) {
          float pv = p[i], mv = m[i], vv = v[i];
          update(pv, g[i], mv, vv, descriptor.correction2_sqrt, descriptor.negative_step, batch.constants);
          p[i] = pv; m[i] = mv; v[i] = vv;
        }
      }
    }
  }
}
}

extern "C" char const* exact_adamw_build_id() {
  return "torch2.5.1-a8d6afb;FP32-foreach;SM80;chunk65536;threads512;ILP4;RN-boundaries;final-FFMA";
}

extern "C" int exact_adamw_attributes(int* output) {
  cudaFuncAttributes attributes;
  auto result = cudaFuncGetAttributes(&attributes, foreach_exact_adamw);
  if (result != cudaSuccess) return -1000 - int(result);
  output[0] = attributes.binaryVersion;
  output[1] = attributes.numRegs;
  output[2] = int(sizeof(Batch));
  return 0;
}

extern "C" int exact_adamw_launch(
    TensorDescriptor const* tensors, int tensor_count, Constants constants,
    std::uintptr_t stream) {
  // Validate every descriptor in this group before its first GPU write. The
  // Python adapter additionally validates all groups/aliases before CPU steps.
  for (int i = 0; i < tensor_count; ++i) {
    auto const& value = tensors[i];
    if (!value.parameter || !value.gradient || !value.first || !value.second ||
        value.length <= 0 || (value.length - 1) / CHUNK > UINT32_MAX) return -1;
  }
  Batch batch{};
  batch.constants = constants;
  int used_tensors = 0, launches = 0;
  auto launch = [&]() {
    foreach_exact_adamw<<<batch.blocks, THREADS, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(batch);
    auto error = cudaGetLastError();
    if (error != cudaSuccess) return -1000 - int(error);
    ++launches;
    batch.blocks = 0;
    used_tensors = 0;
    return 0;
  };
  for (int index = 0; index < tensor_count; ++index) {
    std::int64_t chunks = (tensors[index].length + CHUNK - 1) / CHUNK;
    for (std::int64_t chunk = 0; chunk < chunks;) {
      if (used_tensors == TENSORS || batch.blocks == BLOCKS) {
        int error = launch(); if (error) return error;
      }
      int slot = used_tensors++;
      batch.tensors[slot] = tensors[index];
      while (chunk < chunks && batch.blocks < BLOCKS) {
        batch.block_tensor[batch.blocks] = std::uint8_t(slot);
        batch.block_chunk[batch.blocks] = std::uint32_t(chunk++);
        ++batch.blocks;
      }
    }
  }
  if (batch.blocks) { int error = launch(); if (error) return error; }
  return launches;
}
