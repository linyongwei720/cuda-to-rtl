// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
class VReg<string name, bits<3> enc> : Register<name> {
  let Namespace = "Warp32";
  let HWEncoding = 0;
  let HWEncoding{2-0} = enc;
}
foreach n = 0-7 in {
  let isConstant = !eq(n, 0) in
    def V#n : VReg<"V"#n, n>;
}
// i32 is an internal SelectionDAG legality view, not support for scalar programs.
// V0 is constant only under the compiler ABI, which requires reset and no writes.
def VR : RegisterClass<"Warp32", [i32, v32i32, v32f32, f32], 1024, (sequence "V%u", 0, 7)> {
  let Size = 1024;
}
