declare <32 x i32> @llvm.warp32.laneid.v32i32()
declare <32 x i32> @llvm.warp32.load.global.masked.v32i32.p1(ptr addrspace(1),<32 x i32>)
declare <32 x i32> @llvm.warp32.splat.v32i32(i32)
declare i32 @llvm.warp32.blockdim()
declare i32 @llvm.warp32.blockid()
declare void @llvm.warp32.store.global.masked.v32i32.p1(<32 x i32>,ptr addrspace(1),<32 x i32>)

define void @vector_add(ptr addrspace(1) %arg0, ptr addrspace(1) %arg1, ptr addrspace(1) %arg2, i32 %arg3) #0 {
  %w0 = call i32 @llvm.warp32.blockid()
  %w1 = call i32 @llvm.warp32.blockdim()
  %w2 = mul i32 %w0, %w1
  %w3 = call <32 x i32> @llvm.warp32.laneid.v32i32()
  %w4 = call <32 x i32> @llvm.warp32.splat.v32i32(i32 %w2)
  %w5 = add <32 x i32> %w4, %w3
  %w6 = call <32 x i32> @llvm.warp32.splat.v32i32(i32 %arg3)
  %w7 = icmp ult <32 x i32> %w5, %w6
  %w8 = sext <32 x i1> %w7 to <32 x i32>
  %w9 = and <32 x i32> <i32 -1, i32 -1, i32 -1, i32 -1, i32 -1, i32 -1, i32 -1, i32 -1, i32 -1, i32 -1, i32 -1, i32 -1, i32 -1, i32 -1, i32 -1, i32 -1, i32 -1, i32 -1, i32 -1, i32 -1, i32 -1, i32 -1, i32 -1, i32 -1, i32 -1, i32 -1, i32 -1, i32 -1, i32 -1, i32 -1, i32 -1, i32 -1>, %w8
  %w10 = getelementptr i32, ptr addrspace(1) %arg2, i32 %w2
  %w11 = getelementptr i32, ptr addrspace(1) %arg0, i32 %w2
  %w12 = call <32 x i32> @llvm.warp32.load.global.masked.v32i32.p1(ptr addrspace(1) %w11, <32 x i32> %w9)
  %w13 = getelementptr i32, ptr addrspace(1) %arg1, i32 %w2
  %w14 = call <32 x i32> @llvm.warp32.load.global.masked.v32i32.p1(ptr addrspace(1) %w13, <32 x i32> %w9)
  %w15 = add <32 x i32> %w12, %w14
  call void @llvm.warp32.store.global.masked.v32i32.p1(<32 x i32> %w15, ptr addrspace(1) %w10, <32 x i32> %w9)
  ret void
}
attributes #0={"warp32-kernel"="v2"}
