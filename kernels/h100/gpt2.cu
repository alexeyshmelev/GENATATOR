// FP32 unshifted GPT-2 generation, one token per replay, no training code.
#include <cuda_runtime.h>
#include <cstdint>

__global__ void prepare_token(const float* labels, const float* positions, const float* encoded,
                              const int64_t* previous, const int64_t* index, float* mask, float* hidden) {
    const int column = threadIdx.x;
    const int pos = int(*index);
    const int label = int(*previous);
    hidden[column] = (labels[256 * label + column] + encoded[256 * (pos - 1) + column])
                   + positions[256 * pos + column];
    if (column == 0) mask[pos] = 0.f;
}

__global__ void record_token(const float* logits, float* output, int64_t* index, int64_t* previous) {
    const int pos = int(*index);
    float a = logits[0], b = logits[1];
    output[2 * pos] = a;
    output[2 * pos + 1] = b;
    // torch.argmax picks the first maximum, including the first NaN.
    *previous = !isnan(a) && (b > a || isnan(b));
    *index = pos + 1;
}

// Transformers NewGELUActivation evaluates these as separate PyTorch
// operators. Compile with --fmad=false to preserve every rounding.
__global__ void gelu_new(const float* src, float* dst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float x = src[i];
    float u = 0.79788456080286535588f * (x + 0.044715f * (x * x * x));
    dst[i] = 0.5f * x * (1.f + tanhf(u));
}

extern "C" int prepare(const float* labels, const float* positions, const float* encoded,
                       const int64_t* previous, const int64_t* index, float* mask,
                       float* hidden, uintptr_t stream) {
    prepare_token<<<1,256,0,reinterpret_cast<cudaStream_t>(stream)>>>(
        labels, positions, encoded, previous, index, mask, hidden);
    return int(cudaGetLastError());
}

extern "C" int record_logits(const float* logits, float* output, int64_t* index,
                            int64_t* previous, uintptr_t stream) {
    record_token<<<1,1,0,reinterpret_cast<cudaStream_t>(stream)>>>(logits,output,index,previous);
    return int(cudaGetLastError());
}

extern "C" int activate(const float* x, float* y, uintptr_t stream) {
    gelu_new<<<4,256,0,reinterpret_cast<cudaStream_t>(stream)>>>(x,y);
    return int(cudaGetLastError());
}
