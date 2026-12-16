// H100 pointwise operations. Keep rounding boundaries between PyTorch ops.
// Keep the native intermediate roundings with the loader's --fmad=false.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

template <class T, bool Grad>
__global__ void gated(const T* input, const T* upstream, T* out, int width, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int j = i + i / width * width;
    float x = float(input[j]);
    float gate = float(input[j + width]);
    float cdf = 0.5f * (1.f + erff(x * 0.7071067811865475244f));
    T gelu = T(x * cdf);
    if constexpr (Grad) {
        float dy = float(upstream[i]);
        T dg = T(dy * gate);
        float pdf = expf(-0.5f * x * x) * 0.39894228040143267794f;
        out[j] = T(float(dg) * (cdf + x * pdf));
        out[j + width] = T(dy * float(gelu));
    } else {
        out[i] = T(float(gelu) * gate);
    }
}

template <class T>
void launch_gate(const void* input, const void* upstream, void* out,
                 int width, int count, cudaStream_t stream) {
    int blocks = (count + 255) / 256;
    if (upstream) {
        gated<T,true><<<blocks,256,0,stream>>>(
            (const T*)input, (const T*)upstream, (T*)out, width, count);
    } else {
        gated<T,false><<<blocks,256,0,stream>>>(
            (const T*)input, nullptr, (T*)out, width, count);
    }
}

extern "C" int h100_gate(const void* input, const void* upstream, void* out,
                         int width, int count, int bf16, std::uintptr_t stream) {
    if (!input || !out || width <= 0 || count <= 0 || count % width != 0) return -1;
    auto s = reinterpret_cast<cudaStream_t>(stream);
    if (bf16) launch_gate<__nv_bfloat16>(input, upstream, out, width, count, s);
    else launch_gate<float>(input, upstream, out, width, count, s);
    return int(cudaGetLastError());
}

// Each warp handles one head of Q or K. V is a view in forward. In backward,
// write interleaved QKV gradients directly, without stack, slice or cat.
template <class T, bool Grad>
__global__ void rotate(const T* qkv, const T* cosine, const T* sine,
                       const T* dq, const T* dk, const T* dv, T* out,
                       int heads, int length) {
    const int row = blockIdx.x * 8 + threadIdx.y;
    if (row >= length * heads) return;
    const int component = blockIdx.y;
    const int col = threadIdx.x;
    const int head = row % heads;
    const int pos = row / heads;
    const int index = ((pos * 3 + component) * heads + head) * 64 + col;
    const int offset = row * 64 + col;
    const int phase = pos * 64 + col;
    if constexpr (Grad) {
        if (component == 2) {
            out[index] = dv[offset];
            out[index+32] = dv[offset+32];
            return;
        }
    }
    const T* src = Grad ? (component ? dk : dq) + offset : qkv + index;
    float a = float(src[0]), b = float(src[32]);
    T ca = T(a * float(cosine[phase]));
    T cb = T(b * float(cosine[phase+32]));
    T sb = T(b * float(sine[phase + (Grad ? 32 : 0)]));
    T sa = T(a * float(sine[phase + (Grad ? 0 : 32)]));
    T* dst = out + (Grad ? index : component * length * heads * 64 + offset);
    dst[0] = T(float(ca) + (Grad ? float(sb) : -float(sb)));
    dst[32] = T(float(cb) + (Grad ? -float(sa) : float(sa)));
}

template <class T>
void launch_rope(const void* qkv, const void* cos, const void* sin, const void* dq,
                 const void* dk, const void* dv, void* out, int heads, int length, cudaStream_t s) {
    if (qkv) {
        rotate<T,false><<<dim3((length*heads+7)/8,2),dim3(32,8),0,s>>>((const T*)qkv,
            (const T*)cos, (const T*)sin, nullptr, nullptr, nullptr, (T*)out, heads, length);
    } else {
        rotate<T,true><<<dim3((length*heads+7)/8,3),dim3(32,8),0,s>>>(nullptr,
            (const T*)cos, (const T*)sin, (const T*)dq, (const T*)dk, (const T*)dv,
            (T*)out, heads, length);
    }
}

extern "C" int h100_rope(const void* qkv, const void* cos, const void* sin,
                         const void* dq, const void* dk, const void* dv, void* out,
                         int heads, int length, int bf16, std::uintptr_t stream) {
    if ((!qkv && (!dq || !dk || !dv)) || !cos || !sin || !out || heads<=0 || length<=0) return -1;
    auto s = reinterpret_cast<cudaStream_t>(stream);
    if (bf16) launch_rope<__nv_bfloat16>(qkv,cos,sin,dq,dk,dv,out,heads,length,s);
    else launch_rope<float>(qkv,cos,sin,dq,dk,dv,out,heads,length,s);
    return int(cudaGetLastError());
}
