#pragma once
// Project-owned CUDA source subset; no NVIDIA SDK or binary runtime dependency.
#include <stddef.h>
#define __host__ __attribute__((host))
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define CUDART_VERSION 12000
struct uint3 { unsigned x,y,z; };
struct dim3 {
  unsigned x,y,z;
  __host__ __device__ constexpr dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c) {}
};
#ifdef WARP32_PTX_DEVICE
// Clang's resource header lowers .x/.y/.z to real llvm.nvvm sreg reads.
// The ordinary Warp32 typed-AST frontend retains its existing declarations.
#include <__clang_cuda_builtin_vars.h>
#else
extern const __device__ uint3 threadIdx,blockIdx;
extern const __device__ dim3 blockDim,gridDim;
#endif
__device__ void __syncthreads();
#include "warp32_atomic_builtins.h"
typedef void *cudaStream_t;
enum cudaError_t { cudaSuccess=0,cudaErrorInvalidValue=1,cudaErrorMemoryAllocation=2,
  cudaErrorInvalidConfiguration=9,cudaErrorLaunchFailure=719,cudaErrorNotSupported=801 };
enum cudaMemcpyKind { cudaMemcpyHostToHost=0,cudaMemcpyHostToDevice=1,cudaMemcpyDeviceToHost=2,cudaMemcpyDeviceToDevice=3 };
extern "C" {
__host__ cudaError_t cudaMalloc(void **,size_t);
__host__ cudaError_t cudaFree(void *);
__host__ cudaError_t cudaMemcpy(void *,const void *,size_t,cudaMemcpyKind);
__host__ cudaError_t cudaDeviceSynchronize();
__host__ cudaError_t cudaGetLastError();
__host__ const char *cudaGetErrorString(cudaError_t);
__host__ cudaError_t cudaLaunchKernel(const void *,dim3,dim3,void **,size_t=0,cudaStream_t=0);
__host__ unsigned __cudaPushCallConfiguration(dim3,dim3,size_t=0,cudaStream_t=0);
__host__ cudaError_t __cudaPopCallConfiguration(dim3 *,dim3 *,size_t *,cudaStream_t *);
__host__ cudaError_t cudaConfigureCall(dim3,dim3,size_t=0,cudaStream_t=0);
__host__ cudaError_t cudaSetupArgument(const void *,size_t,size_t);
__host__ cudaError_t cudaLaunch(const void *);
// Generated registration uses the actual Clang host stub address.
__host__ void warp32RegisterKernel(const void *,const char *,const char *,const int *,unsigned,unsigned,unsigned,const char *,unsigned=32);
}
template<class T> __host__ inline cudaError_t cudaMalloc(T **p,size_t n) { return cudaMalloc((void **)p,n); }
