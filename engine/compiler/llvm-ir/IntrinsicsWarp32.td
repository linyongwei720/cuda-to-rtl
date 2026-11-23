// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Addresses are unsigned word offsets into external Warp32 data RAM, not pointers.
// Deliberately NOT argmemonly/inaccessiblememonly/speculatable: unknown global RAM.
let TargetPrefix = "warp32" in {
  // Native lane exchange observes hidden execution-mask state and may fault.
  // Keep unknown effects/convergence even when its returned value is unused.
  def int_warp32_shuffle_idx_i32 : DefaultAttrsIntrinsic<[llvm_v32i32_ty],
      [llvm_v32i32_ty,llvm_v32i32_ty],[IntrHasSideEffects,IntrConvergent,IntrNoDuplicate]>;
  def int_warp32_shuffle_idx_f32 : DefaultAttrsIntrinsic<[llvm_v32f32_ty],
      [llvm_v32f32_ty,llvm_v32i32_ty],[IntrHasSideEffects,IntrConvergent,IntrNoDuplicate]>;
  // Device-only global i32 atomic add: per-lane byte address, addend, mask.
  // Active results are the old value; inactive IR results are zero. Conservative
  // unknown read/write effects preserve ordering even when the result is unused.
  def int_warp32_atomic_add_global_masked : DefaultAttrsIntrinsic<[llvm_v32i32_ty],
      [llvm_v32i32_ty,llvm_v32i32_ty,llvm_v32i32_ty],
      [IntrHasSideEffects,IntrConvergent,IntrNoDuplicate]>;
  def int_warp32_fence_device : DefaultAttrsIntrinsic<[],[],
      [IntrHasSideEffects,IntrConvergent,IntrNoDuplicate]>;
  // Structured serialized control. Scalar results are uniform any-lane tests,
  // not a sample of lane zero. Unknown memory effects serialize masked memory
  // with the hidden execution-mask state. Each call is convergent/nonduplicable.
  def int_warp32_simt_split : DefaultAttrsIntrinsic<[llvm_i32_ty], [llvm_v32i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrNoDuplicate]>;
  def int_warp32_simt_else : DefaultAttrsIntrinsic<[llvm_i32_ty], [],
      [IntrHasSideEffects, IntrConvergent, IntrNoDuplicate]>;
  def int_warp32_simt_join : DefaultAttrsIntrinsic<[], [],
      [IntrHasSideEffects, IntrConvergent, IntrNoDuplicate]>;
  // Stateful, full-warp tile operations. Unknown read/write memory deliberately
  // serializes these with one another and external RAM. Never pure/speculatable:
  // even an unused READ observes validity, and S8 updates the hidden accumulator.
  def int_warp32_mma_load_a : DefaultAttrsIntrinsic<[], [llvm_v32i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrNoDuplicate, ImmArg<ArgIndex<1>>]>;
  def int_warp32_mma_load_b : DefaultAttrsIntrinsic<[], [llvm_v32i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrNoDuplicate, ImmArg<ArgIndex<1>>]>;
  def int_warp32_mma_load_c : DefaultAttrsIntrinsic<[], [llvm_v32i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrNoDuplicate, ImmArg<ArgIndex<1>>]>;
  def int_warp32_mma_zero : DefaultAttrsIntrinsic<[], [],
      [IntrHasSideEffects, IntrConvergent, IntrNoDuplicate]>;
  def int_warp32_mma_s8 : DefaultAttrsIntrinsic<[], [],
      [IntrHasSideEffects, IntrConvergent, IntrNoDuplicate]>;
  def int_warp32_mma_read : DefaultAttrsIntrinsic<[llvm_v32i32_ty], [llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrNoDuplicate, ImmArg<ArgIndex<0>>]>;
  def int_warp32_blockid : DefaultAttrsIntrinsic<[llvm_i32_ty],[],[IntrNoMem,IntrSpeculatable]>;
  def int_warp32_griddim : DefaultAttrsIntrinsic<[llvm_i32_ty],[],[IntrNoMem,IntrSpeculatable]>;
  def int_warp32_blockdim : DefaultAttrsIntrinsic<[llvm_i32_ty],[],[IntrNoMem,IntrSpeculatable]>;
  def int_warp32_warpid : DefaultAttrsIntrinsic<[llvm_i32_ty],[],[IntrNoMem,IntrSpeculatable]>;
  def int_warp32_barrier : DefaultAttrsIntrinsic<[],[],[IntrHasSideEffects,IntrConvergent,IntrNoDuplicate]>;
  def int_warp32_load_shared_masked : DefaultAttrsIntrinsic<[llvm_anyvector_ty],
      [llvm_anyptr_ty,LLVMMatchType<0>],[IntrReadMem]>;
  def int_warp32_store_shared_masked : DefaultAttrsIntrinsic<[],
      [llvm_anyvector_ty,llvm_anyptr_ty,LLVMMatchType<0>],[IntrWriteMem]>;
  def int_warp32_splat : DefaultAttrsIntrinsic<[llvm_anyvector_ty],[llvm_i32_ty],[IntrNoMem,IntrSpeculatable]>;
  def int_warp32_load_global_masked : DefaultAttrsIntrinsic<[llvm_anyvector_ty],
      [llvm_anyptr_ty,LLVMMatchType<0>],[IntrReadMem]>;
  def int_warp32_store_global_masked : DefaultAttrsIntrinsic<[],
      [llvm_anyvector_ty,llvm_anyptr_ty,LLVMMatchType<0>],[IntrWriteMem]>;
  // Explicit byte addresses for each lane. No affine/uniform address promise.
  // Inactive lanes perform no access and load zero, via a bundled mask region.
  def int_warp32_gather_global_masked : DefaultAttrsIntrinsic<[llvm_v32i32_ty],
      [llvm_v32i32_ty,llvm_v32i32_ty],[IntrReadMem]>;
  def int_warp32_scatter_global_masked : DefaultAttrsIntrinsic<[],
      [llvm_v32i32_ty,llvm_v32i32_ty,llvm_v32i32_ty],[IntrWriteMem]>;
  def int_warp32_gather_shared_masked : DefaultAttrsIntrinsic<[llvm_v32i32_ty],
      [llvm_v32i32_ty,llvm_v32i32_ty],[IntrReadMem]>;
  def int_warp32_scatter_shared_masked : DefaultAttrsIntrinsic<[],
      [llvm_v32i32_ty,llvm_v32i32_ty,llvm_v32i32_ty],[IntrWriteMem]>;
  def int_warp32_laneid : DefaultAttrsIntrinsic<[llvm_anyvector_ty], [],
      [IntrNoMem, IntrSpeculatable]>;
  // Mask is an explicit v32i32 nonzero condition. Inactive load results are zero.
  def int_warp32_load_masked : DefaultAttrsIntrinsic<[llvm_anyvector_ty],
      [LLVMMatchType<0>, llvm_i32_ty], [IntrReadMem, ImmArg<ArgIndex<1>>]>;
  def int_warp32_store_masked : DefaultAttrsIntrinsic<[],
      [llvm_anyvector_ty, LLVMMatchType<0>, llvm_i32_ty],
      [IntrWriteMem, ImmArg<ArgIndex<2>>]>;
  def int_warp32_load : DefaultAttrsIntrinsic<[llvm_anyvector_ty], [llvm_i32_ty],
      [IntrReadMem, ImmArg<ArgIndex<0>>]>;
  def int_warp32_store : DefaultAttrsIntrinsic<[], [llvm_anyvector_ty, llvm_i32_ty],
      [IntrWriteMem, ImmArg<ArgIndex<1>>]>;
  // Explicit uniform addressing: lane 0 of base + signed word displacement.
  def int_warp32_load_uniform : DefaultAttrsIntrinsic<[llvm_anyvector_ty],
      [LLVMMatchType<0>, llvm_i32_ty], [IntrReadMem, ImmArg<ArgIndex<1>>]>;
  def int_warp32_store_uniform : DefaultAttrsIntrinsic<[],
      [llvm_anyvector_ty, LLVMMatchType<0>, llvm_i32_ty],
      [IntrWriteMem, ImmArg<ArgIndex<2>>]>;
  // Explicit uniform scalar view. Only eq/ne feeding br is admitted by the ABI.
  def int_warp32_lane0 : DefaultAttrsIntrinsic<[llvm_i32_ty], [llvm_anyvector_ty],
      [IntrNoMem, IntrSpeculatable]>;
}
