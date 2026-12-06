// Isolated two-GEMM FP16 high/residual projection, FP32 accumulator/output.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cstdint>
struct State { cublasHandle_t handle; void* workspace; size_t bytes; };
__global__ void pack_live(float const* x,half* packed,int m,int k){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=m*k)return;int row=i/k,col=i%k;
 float value=x[i];half high=__float2half_rn(value);
 half low=__float2half_rn(__fmul_rn(__fsub_rn(value,__half2float(high)),2048.0f));
 packed[row*(2*k)+col]=high;packed[row*(2*k)+k+col]=low;
}
extern "C" int ec_create(void** output,void* workspace,size_t bytes){
 State* state=new State;state->workspace=workspace;state->bytes=bytes;
 int status=int(cublasCreate(&state->handle));if(status){delete state;return status;}
 status=int(cublasSetMathMode(state->handle,cublasMath_t(CUBLAS_DEFAULT_MATH|CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION)));
 if(status){cublasDestroy(state->handle);delete state;return status;}
 *output=state;return 0;
}
extern "C" int ec_launch(void* pointer,float const* x,half const* weights,half* packed,float* output,int m,int n,int k,std::uintptr_t stream_value){
 State* state=static_cast<State*>(pointer);cudaStream_t stream=reinterpret_cast<cudaStream_t>(stream_value);
 int status=int(cublasSetStream(state->handle,stream));if(status)return 100+status;
 status=int(cublasSetWorkspace(state->handle,state->workspace,state->bytes));if(status)return 200+status;
 pack_live<<<(m*k+255)/256,256,0,stream>>>(x,packed,m,k);
 float one=1.0f,zero=0.0f,scale=1.0f/2048.0f;
 status=int(cublasGemmEx(state->handle,CUBLAS_OP_T,CUBLAS_OP_N,n,m,2*k,&one,weights,CUDA_R_16F,2*k,packed,CUDA_R_16F,2*k,&zero,output,CUDA_R_32F,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
 if(status)return 300+status;
 status=int(cublasGemmEx(state->handle,CUBLAS_OP_T,CUBLAS_OP_N,n,m,k,&one,weights+k,CUDA_R_16F,2*k,packed,CUDA_R_16F,2*k,&scale,output,CUDA_R_32F,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
 if(status)return 400+status;return int(cudaGetLastError());
}
extern "C" int ec_destroy(void* pointer){State* state=static_cast<State*>(pointer);int status=int(cublasDestroy(state->handle));delete state;return status;}
