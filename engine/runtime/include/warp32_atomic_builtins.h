#pragma once
// This exact project-owned device declaration is bound by the typed AST driver.
// No host implementation or NVIDIA binary runtime is implied.
#ifdef WARP32_PTX_DEVICE
__device__ __attribute__((always_inline)) inline int atomicAdd(int *address,int value) {
    return __nvvm_atom_add_gen_i(address,value);
}
#else
__device__ int atomicAdd(int *address, int value);
#endif
