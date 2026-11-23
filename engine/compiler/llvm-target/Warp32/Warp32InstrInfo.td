// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
def Warp32Halt : SDNode<"Warp32ISD::HALT", SDTypeProfile<0, 0, []>,
                       [SDNPHasChain]>;
def HALT : Instruction {
  let Namespace = "Warp32";
  let OutOperandList = (outs);
  let InOperandList = (ins);
  let AsmString = "HALT";
  let Pattern = [(Warp32Halt)];
  let Size = 4;
  let isReturn = 1;
  let isTerminator = 1;
  let isBarrier = 1;
  let hasSideEffects = 1;
  let mayLoad = 0;
  let mayStore = 0;
}

def WordAddress : Operand<i32>;

def Warp32Ballot : SDNode<"Warp32ISD::BALLOT",
    SDTypeProfile<1,1,[SDTCisVT<0,v32i32>,SDTCisSameAs<0,1>]>>;

def Warp32ShuffleIdx : SDNode<"Warp32ISD::SHUFFLE_IDX",
    SDTypeProfile<1,2,[SDTCisVT<0,v32i32>,SDTCisSameAs<0,1>,SDTCisSameAs<0,2>]>,
    [SDNPHasChain,SDNPSideEffect,SDNPMayLoad,SDNPMayStore]>;
def Warp32ShuffleFull : SDNode<"Warp32ISD::SHUFFLE_FULL",
    SDTypeProfile<1,2,[SDTCisVT<0,v32i32>,SDTCisSameAs<0,1>,SDTCisSameAs<0,2>]>>;
def CompareCondition : Operand<i32> { let PrintMethod = "printCondition"; }
def Warp32Cmp : SDNode<"Warp32ISD::CMP",
    SDTypeProfile<1, 3, [SDTCisVT<0, v32i32>, SDTCisSameAs<0, 1>,
                        SDTCisSameAs<0, 2>, SDTCisVT<3, i32>]>>;
def Warp32Select : SDNode<"Warp32ISD::SELECT",
    SDTypeProfile<1, 3, [SDTCisVT<0, v32i32>, SDTCisSameAs<0, 1>,
                        SDTCisSameAs<0, 2>, SDTCisSameAs<0, 3>]>>;
def SImm19 : Operand<i32>;
def Warp32LoadR : SDNode<"Warp32ISD::LOADR",
    SDTypeProfile<1, 2, [SDTCisVT<0, v32i32>, SDTCisVT<1, v32i32>, SDTCisVT<2, i32>]>,
    [SDNPHasChain, SDNPMayLoad, SDNPMemOperand]>;
def Warp32StoreR : SDNode<"Warp32ISD::STORER",
    SDTypeProfile<0, 3, [SDTCisVT<0, v32i32>, SDTCisSameAs<0, 1>, SDTCisVT<2, i32>]>,
    [SDNPHasChain, SDNPMayStore, SDNPMemOperand]>;
def SImm25 : Operand<i32>;
def Warp32Movi : SDNode<"Warp32ISD::MOVI",
    SDTypeProfile<1, 1, [SDTCisVT<0, v32i32>, SDTCisVT<1, i32>]>>;
def BranchTarget : Operand<OtherVT>;

def Warp32SimtSplitTest : SDNode<"Warp32ISD::SIMT_SPLIT_TEST",
    SDTypeProfile<1,1,[SDTCisVT<0,i32>,SDTCisVT<1,v32i32>]>,[SDNPHasChain,SDNPSideEffect,SDNPMayLoad,SDNPMayStore]>;
def Warp32SimtElseTest : SDNode<"Warp32ISD::SIMT_ELSE_TEST",
    SDTypeProfile<1,0,[SDTCisVT<0,i32>]>,[SDNPHasChain,SDNPSideEffect,SDNPMayLoad,SDNPMayStore]>;
def Warp32SimtJoin : SDNode<"Warp32ISD::SIMT_JOIN",SDTypeProfile<0,0,[]>,[SDNPHasChain,SDNPSideEffect,SDNPMayLoad,SDNPMayStore]>;
def Warp32Lane0 : SDNode<"Warp32ISD::LANE0",
    SDTypeProfile<1, 1, [SDTCisVT<0, i32>, SDTCisVT<1, v32i32>]>>;
def : Pat<(Warp32Lane0 VR:$src), (COPY_TO_REGCLASS VR:$src, VR)>;
def Warp32BEQ : SDNode<"Warp32ISD::BEQ",
    SDTypeProfile<0, 3, [SDTCisVT<0, i32>, SDTCisSameAs<0, 1>, SDTCisVT<2, OtherVT>]>,
    [SDNPHasChain]>;
def Warp32BNE : SDNode<"Warp32ISD::BNE",
    SDTypeProfile<0, 3, [SDTCisVT<0, i32>, SDTCisSameAs<0, 1>, SDTCisVT<2, OtherVT>]>,
    [SDNPHasChain]>;
def Warp32Load : SDNode<"Warp32ISD::LOAD",
    SDTypeProfile<1, 1, [SDTCisVT<0, v32i32>, SDTCisVT<1, i32>]>,
    [SDNPHasChain, SDNPMayLoad, SDNPMemOperand]>;
def Warp32Store : SDNode<"Warp32ISD::STORE",
    SDTypeProfile<0, 2, [SDTCisVT<0, v32i32>, SDTCisVT<1, i32>]>,
    [SDNPHasChain, SDNPMayStore, SDNPMemOperand]>;
class Warp32Inst<dag outs, dag ins, string asm, list<dag> patterns> : Instruction {
  let Namespace = "Warp32";
  let OutOperandList = outs;
  let InOperandList = ins;
  let AsmString = asm;
  let Pattern = patterns;
  let Size = 4;
  let hasSideEffects = 0;
}

def SHFL_IDX : Warp32Inst<(outs VR:$rd),(ins VR:$src,VR:$index),"SHFL.IDX $rd, $src, $index",
    [(set VR:$rd,(Warp32ShuffleIdx VR:$src,VR:$index))]> {
  let hasSideEffects=1; let isConvergent=1; let isNotDuplicable=1; let mayLoad=1; let mayStore=1;
}
// Internal selection only: ABI-proven full-warp butterfly with in-range peers.
// Same hardware instruction as SHFL_IDX; explicit user calls retain its chain.
def SHFL_FULL : Warp32Inst<(outs VR:$rd),(ins VR:$src,VR:$index),"SHFL.IDX $rd, $src, $index",
    [(set VR:$rd,(Warp32ShuffleFull VR:$src,VR:$index))]> {
  let isConvergent=1; let isNotDuplicable=1; let mayLoad=0; let mayStore=0;
}

def BALLOT : Warp32Inst<(outs VR:$rd),(ins VR:$pred),"BALLOT $rd, $pred",
    [(set VR:$rd,(Warp32Ballot VR:$pred))]> {
  let mayLoad=0;let mayStore=0;let isConvergent=1;let isNotDuplicable=1;
}

def SIMT_SPLIT_TEST : Warp32Inst<(outs VR:$any),(ins VR:$pred),"",
    [(set VR:$any,(Warp32SimtSplitTest VR:$pred))]> {
  let isPseudo=1;let hasSideEffects=1;let isConvergent=1;let isNotDuplicable=1;let mayLoad=1;let mayStore=1;
}
def SIMT_ELSE_TEST : Warp32Inst<(outs VR:$any),(ins),"",[(set VR:$any,(Warp32SimtElseTest))]> {
  let isPseudo=1;let hasSideEffects=1;let isConvergent=1;let isNotDuplicable=1;let mayLoad=1;let mayStore=1;
}
def SIMT_JOIN : Warp32Inst<(outs),(ins),"JOIN",[(Warp32SimtJoin)]> {
  let hasSideEffects=1;let isConvergent=1;let isNotDuplicable=1;let mayLoad=1;let mayStore=1;
}
class Warp32SIMTBranch<dag operands,string text> : Warp32Inst<(outs),operands,text,[]> {
  let isBranch=1;let isTerminator=1;let hasSideEffects=1;let isConvergent=1;let isNotDuplicable=1;
  let mayLoad=1;let mayStore=1;
}
def SIMT_SPLIT_BRANCH : Warp32SIMTBranch<(ins VR:$pred,BranchTarget:$otherwise,BranchTarget:$ontrue),""> {
  let isPseudo=1;let isBarrier=1;
}
def SIMT_ELSE_BRANCH : Warp32SIMTBranch<(ins BranchTarget:$join,BranchTarget:$onfalse),""> {
  let isPseudo=1;let isBarrier=1;
}
def SIMT_JOIN_BRANCH : Warp32SIMTBranch<(ins BranchTarget:$continue),""> {
  let isPseudo=1;let isBarrier=1;
}
def SIMT_SPLIT : Warp32SIMTBranch<(ins VR:$pred,BranchTarget:$otherwise),"SPLIT $pred, $otherwise">;
def SIMT_ELSE : Warp32SIMTBranch<(ins BranchTarget:$join),"ELSE $join">;

// All tile operations use a chain and unmodelled side effects. Conservative
// mayLoad/mayStore flags also stop machine scheduling across external RAM.
class Warp32MatrixChunkNode<string name> : SDNode<name,
    SDTypeProfile<0,2,[SDTCisVT<0,v32i32>,SDTCisVT<1,i32>]>,
    [SDNPHasChain,SDNPSideEffect,SDNPMayLoad,SDNPMayStore]>;
def Warp32MmaLoadA : Warp32MatrixChunkNode<"Warp32ISD::MMA_LOAD_A">;
def Warp32MmaLoadB : Warp32MatrixChunkNode<"Warp32ISD::MMA_LOAD_B">;
def Warp32MmaLoadC : Warp32MatrixChunkNode<"Warp32ISD::MMA_LOAD_C">;
def Warp32MmaZero : SDNode<"Warp32ISD::MMA_ZERO",SDTypeProfile<0,0,[]>,[SDNPHasChain,SDNPSideEffect,SDNPMayLoad,SDNPMayStore]>;
def Warp32MmaS8 : SDNode<"Warp32ISD::MMA_S8",SDTypeProfile<0,0,[]>,[SDNPHasChain,SDNPSideEffect,SDNPMayLoad,SDNPMayStore]>;
def Warp32MmaRead : SDNode<"Warp32ISD::MMA_READ",
    SDTypeProfile<1,1,[SDTCisVT<0,v32i32>,SDTCisVT<1,i32>]>,[SDNPHasChain,SDNPSideEffect,SDNPMayLoad,SDNPMayStore]>;
class Warp32MatrixInst<dag outs,dag ins,string asm,list<dag> patterns> : Warp32Inst<outs,ins,asm,patterns> {
  let hasSideEffects=1;
  let mayLoad=1;
  let mayStore=1;
  let isConvergent=1;
  let isNotDuplicable=1;
}
class Warp32MatrixLoad<string mnemonic,SDNode node> :
    Warp32MatrixInst<(outs),(ins VR:$src,i32imm:$chunk),mnemonic # " $src, $chunk",
      [(node VR:$src,timm:$chunk)]>;
def MMA_LOAD_A : Warp32MatrixLoad<"MMA.LOAD.A",Warp32MmaLoadA>;
def MMA_LOAD_B : Warp32MatrixLoad<"MMA.LOAD.B",Warp32MmaLoadB>;
def MMA_LOAD_C : Warp32MatrixLoad<"MMA.LOAD.C",Warp32MmaLoadC>;
def MMA_ZERO : Warp32MatrixInst<(outs),(ins),"MMA.ZERO",[(Warp32MmaZero)]>;
def MMA_S8 : Warp32MatrixInst<(outs),(ins),"MMA.S8",[(Warp32MmaS8)]>;
def MMA_READ : Warp32MatrixInst<(outs VR:$rd),(ins i32imm:$chunk),"MMA.READ $rd, $chunk",
    [(set VR:$rd,(Warp32MmaRead timm:$chunk))]>;
def ADD : Warp32Inst<(outs VR:$rd), (ins VR:$rs1, VR:$rs2),
    "ADD $rd, $rs1, $rs2", [(set VR:$rd, (v32i32 (add VR:$rs1, VR:$rs2)))]> {
  let isCommutable = 1;
  let mayLoad = 0;
  let mayStore = 0;
}
class Warp32Floating<string mnemonic,SDNode node> :
    Warp32Inst<(outs VR:$rd),(ins VR:$a,VR:$b),mnemonic # " $rd, $a, $b",
      [(set VR:$rd,(v32f32 (node (v32f32 VR:$a),(v32f32 VR:$b))))]> {
  let mayLoad=0;let mayStore=0;
}
def FADD : Warp32Floating<"FADD",fadd> {let isCommutable=1;}
def FMUL : Warp32Floating<"FMUL",fmul> {let isCommutable=1;}
def FFMA : Warp32Inst<(outs VR:$rd),(ins VR:$a,VR:$b,VR:$c),"FFMA $rd, $a, $b, $c",
    [(set VR:$rd,(v32f32 (fma (v32f32 VR:$a),(v32f32 VR:$b),(v32f32 VR:$c))))]> {
  let mayLoad=0;let mayStore=0;
}

def SUB : Warp32Inst<(outs VR:$rd), (ins VR:$rs1, VR:$rs2),
    "SUB $rd, $rs1, $rs2", [(set VR:$rd, (v32i32 (sub VR:$rs1, VR:$rs2)))]> {
  let mayLoad = 0;
  let mayStore = 0;
}
def MOVI : Warp32Inst<(outs VR:$rd), (ins SImm25:$value),
    "MOVI $rd, $value", [(set VR:$rd, (Warp32Movi timm:$value))]> {
  let mayLoad = 0;
  let mayStore = 0;
}
class Warp32Logic<string mnemonic, SDNode node> :
    Warp32Inst<(outs VR:$rd), (ins VR:$rs1, VR:$rs2),
        mnemonic # " $rd, $rs1, $rs2", [(set VR:$rd, (v32i32 (node VR:$rs1, VR:$rs2)))]> {
  let isCommutable = 1;
  let mayLoad = 0;
  let mayStore = 0;
}
def AND : Warp32Logic<"AND", and>;
def OR : Warp32Logic<"OR", or>;
def XOR : Warp32Logic<"XOR", xor>;

class Warp32Integer<string mnemonic,SDNode node> :
    Warp32Inst<(outs VR:$rd),(ins VR:$rs1,VR:$rs2),mnemonic # " $rd, $rs1, $rs2",
      [(set VR:$rd,(v32i32 (node VR:$rs1,(v32i32 VR:$rs2))))]> {let mayLoad=0;let mayStore=0;}
def MUL : Warp32Integer<"MUL",mul> {let isCommutable=1;}
def SHL : Warp32Integer<"SHL",shl>;
def LSHR : Warp32Integer<"LSHR",srl>;
def ASHR : Warp32Integer<"ASHR",sra>;
class Warp32ScalarIntegerNode<string name> : SDNode<name,
    SDTypeProfile<1,2,[SDTCisVT<0,i32>,SDTCisSameAs<0,1>,SDTCisSameAs<0,2>]>>;
def Warp32IntMul : Warp32ScalarIntegerNode<"Warp32ISD::INT_MUL">;
def Warp32IntShl : Warp32ScalarIntegerNode<"Warp32ISD::INT_SHL">;
def : Pat<(Warp32IntMul VR:$a,VR:$b),(MUL VR:$a,VR:$b)>;
def : Pat<(Warp32IntShl VR:$a,VR:$b),(SHL VR:$a,VR:$b)>;
def : Pat<(i32 (srl VR:$a,(i32 VR:$b))),(LSHR VR:$a,VR:$b)>;
def : Pat<(i32 (sra VR:$a,(i32 VR:$b))),(ASHR VR:$a,VR:$b)>;
def : Pat<(i32 (add VR:$a,VR:$b)),(ADD VR:$a,VR:$b)>;
def : Pat<(i32 (sub VR:$a,VR:$b)),(SUB VR:$a,VR:$b)>;
def : Pat<(i32 (and VR:$a,VR:$b)),(AND VR:$a,VR:$b)>;
def : Pat<(i32 (or VR:$a,VR:$b)),(OR VR:$a,VR:$b)>;
def : Pat<(i32 (xor VR:$a,VR:$b)),(XOR VR:$a,VR:$b)>;
def Warp32Context : SDNode<"Warp32ISD::CONTEXT",SDTypeProfile<1,1,[SDTCisVT<0,i32>,SDTCisVT<1,i32>]>>;
def SREG : Warp32Inst<(outs VR:$rd),(ins i32imm:$selector),"SREG $rd, $selector",
    [(set VR:$rd,(Warp32Context timm:$selector))]> { let mayLoad=0; let mayStore=0; }
def LOADG : Warp32Inst<(outs VR:$rd),(ins VR:$ptr),"LOADG $rd, $ptr",[]> {let mayLoad=1;let mayStore=0;}
def STOREG : Warp32Inst<(outs),(ins VR:$ptr,VR:$data),"STOREG $ptr, $data",[]> {let mayLoad=0;let mayStore=1;}
def LOADS : Warp32Inst<(outs VR:$rd),(ins VR:$ptr),"LOADS $rd, $ptr",[]> {let mayLoad=1;let mayStore=0;}
def STORES : Warp32Inst<(outs),(ins VR:$ptr,VR:$data),"STORES $ptr, $data",[]> {let mayLoad=0;let mayStore=1;}
def Warp32Barrier : SDNode<"Warp32ISD::BARRIER",SDTypeProfile<0,0,[]>,[SDNPHasChain,SDNPSideEffect,SDNPMayLoad,SDNPMayStore]>;
def BARRIER : Warp32Inst<(outs),(ins),"BARRIER",[(Warp32Barrier)]> {
  let hasSideEffects=1;let mayLoad=1;let mayStore=1;let isConvergent=1;let isNotDuplicable=1;
}
def Warp32SharedLoad : SDNode<"Warp32ISD::SHARED_LOAD",
    SDTypeProfile<1,2,[SDTCisVT<0,v32i32>,SDTCisVT<1,i32>,SDTCisVT<2,v32i32>]>,[SDNPHasChain,SDNPMayLoad,SDNPMemOperand]>;
def Warp32SharedStore : SDNode<"Warp32ISD::SHARED_STORE",
    SDTypeProfile<0,3,[SDTCisVT<0,v32i32>,SDTCisVT<1,i32>,SDTCisVT<2,v32i32>]>,[SDNPHasChain,SDNPMayStore,SDNPMemOperand]>;
def SHARED_LOAD : Warp32Inst<(outs VR:$rd),(ins VR:$ptr,VR:$cond),"",
    [(set VR:$rd,(Warp32SharedLoad VR:$ptr,VR:$cond))]> {
  let isPseudo=1;let mayLoad=1;let mayStore=0;let Constraints="@earlyclobber $rd";
}
def SHARED_STORE : Warp32Inst<(outs),(ins VR:$data,VR:$ptr,VR:$cond),"",
    [(Warp32SharedStore VR:$data,VR:$ptr,VR:$cond)]> {let isPseudo=1;let mayLoad=0;let mayStore=1;}
def Warp32GlobalLoad : SDNode<"Warp32ISD::GLOBAL_LOAD",
    SDTypeProfile<1,2,[SDTCisVT<0,v32i32>,SDTCisVT<1,i32>,SDTCisVT<2,v32i32>]>,[SDNPHasChain,SDNPMayLoad,SDNPMemOperand]>;
def Warp32GlobalStore : SDNode<"Warp32ISD::GLOBAL_STORE",
    SDTypeProfile<0,3,[SDTCisVT<0,v32i32>,SDTCisVT<1,i32>,SDTCisVT<2,v32i32>]>,[SDNPHasChain,SDNPMayStore,SDNPMemOperand]>;
def GLOBAL_LOAD : Warp32Inst<(outs VR:$rd),(ins VR:$ptr,VR:$cond),"",
    [(set VR:$rd,(Warp32GlobalLoad VR:$ptr,VR:$cond))]> {
  let isPseudo=1;let mayLoad=1;let mayStore=0;let Constraints="@earlyclobber $rd";
}
def GLOBAL_STORE : Warp32Inst<(outs),(ins VR:$data,VR:$ptr,VR:$cond),"",
    [(Warp32GlobalStore VR:$data,VR:$ptr,VR:$cond)]> {let isPseudo=1;let mayLoad=0;let mayStore=1;}


def Warp32AtomicAdd : SDNode<"Warp32ISD::ATOMIC_ADD_GLOBAL",
    SDTypeProfile<1,3,[SDTCisVT<0,v32i32>,SDTCisSameAs<0,1>,SDTCisSameAs<0,2>,SDTCisSameAs<0,3>]>,
    [SDNPHasChain,SDNPSideEffect,SDNPMayLoad,SDNPMayStore,SDNPMemOperand]>;
def ATOMIC_GLOBAL_ADD : Warp32Inst<(outs VR:$rd),(ins VR:$ptr,VR:$value,VR:$cond),"",
    [(set VR:$rd,(Warp32AtomicAdd VR:$ptr,VR:$value,VR:$cond))]> {
  let isPseudo=1;let hasSideEffects=1;let mayLoad=1;let mayStore=1;
  let isConvergent=1;let isNotDuplicable=1;let Constraints="@earlyclobber $rd";
}
def ATOM_ADD : Warp32Inst<(outs VR:$rd),(ins VR:$ptr,VR:$value),"ATOM.ADD $rd, $ptr, $value",[]> {
  let hasSideEffects=1;let mayLoad=1;let mayStore=1;let isConvergent=1;let isNotDuplicable=1;
}
def Warp32FenceDevice : SDNode<"Warp32ISD::FENCE_DEVICE",SDTypeProfile<0,0,[]>,
    [SDNPHasChain,SDNPSideEffect,SDNPMayLoad,SDNPMayStore]>;
def FENCE_DEVICE : Warp32Inst<(outs),(ins),"FENCE.DEVICE",[(Warp32FenceDevice)]> {
  let hasSideEffects=1;let mayLoad=1;let mayStore=1;let isConvergent=1;let isNotDuplicable=1;
}

class Warp32GatherNode<string name> : SDNode<name,
    SDTypeProfile<1,2,[SDTCisVT<0,v32i32>,SDTCisSameAs<0,1>,SDTCisSameAs<0,2>]>,
    [SDNPHasChain,SDNPMayLoad,SDNPMemOperand]>;
class Warp32ScatterNode<string name> : SDNode<name,
    SDTypeProfile<0,3,[SDTCisVT<0,v32i32>,SDTCisSameAs<0,1>,SDTCisSameAs<0,2>]>,
    [SDNPHasChain,SDNPMayStore,SDNPMemOperand]>;
def Warp32GatherGlobal : Warp32GatherNode<"Warp32ISD::GATHER_GLOBAL">;
def Warp32ScatterGlobal : Warp32ScatterNode<"Warp32ISD::SCATTER_GLOBAL">;
def Warp32GatherShared : Warp32GatherNode<"Warp32ISD::GATHER_SHARED">;
def Warp32ScatterShared : Warp32ScatterNode<"Warp32ISD::SCATTER_SHARED">;
class Warp32GatherPseudo<SDNode node> : Warp32Inst<(outs VR:$rd),(ins VR:$ptr,VR:$cond),"",
    [(set VR:$rd,(node VR:$ptr,VR:$cond))]> {
  let isPseudo=1;let mayLoad=1;let mayStore=0;let Constraints="@earlyclobber $rd";
}
class Warp32ScatterPseudo<SDNode node> : Warp32Inst<(outs),(ins VR:$data,VR:$ptr,VR:$cond),"",
    [(node VR:$data,VR:$ptr,VR:$cond)]> {let isPseudo=1;let mayLoad=0;let mayStore=1;}
def LANE_GLOBAL_LOAD : Warp32GatherPseudo<Warp32GatherGlobal>;
def LANE_GLOBAL_STORE : Warp32ScatterPseudo<Warp32ScatterGlobal>;
def LANE_SHARED_LOAD : Warp32GatherPseudo<Warp32GatherShared>;
def LANE_SHARED_STORE : Warp32ScatterPseudo<Warp32ScatterShared>;
def GATHER_G : Warp32Inst<(outs VR:$rd),(ins VR:$ptr),"GATHER.G $rd, $ptr",[]> {let mayLoad=1;let mayStore=0;}
def SCATTER_G : Warp32Inst<(outs),(ins VR:$ptr,VR:$data),"SCATTER.G $ptr, $data",[]> {let mayLoad=0;let mayStore=1;}
def GATHER_S : Warp32Inst<(outs VR:$rd),(ins VR:$ptr),"GATHER.S $rd, $ptr",[]> {let mayLoad=1;let mayStore=0;}
def SCATTER_S : Warp32Inst<(outs),(ins VR:$ptr,VR:$data),"SCATTER.S $ptr, $data",[]> {let mayLoad=0;let mayStore=1;}

def Warp32LaneID : SDNode<"Warp32ISD::LANEID", SDTypeProfile<1,0,[SDTCisVT<0,v32i32>]>>;
def Warp32MaskedLoad : SDNode<"Warp32ISD::MASKED_LOAD",
    SDTypeProfile<1,2,[SDTCisVT<0,v32i32>,SDTCisVT<1,v32i32>,SDTCisVT<2,i32>]>,
    [SDNPHasChain,SDNPMayLoad,SDNPMemOperand]>;
def Warp32MaskedStore : SDNode<"Warp32ISD::MASKED_STORE",
    SDTypeProfile<0,3,[SDTCisVT<0,v32i32>,SDTCisVT<1,v32i32>,SDTCisVT<2,i32>]>,
    [SDNPHasChain,SDNPMayStore,SDNPMemOperand]>;
def LANEID : Warp32Inst<(outs VR:$rd),(ins),"LANEID $rd",
    [(set VR:$rd,(Warp32LaneID))]> { let mayLoad=0; let mayStore=0; }
def SETMASK : Warp32Inst<(outs),(ins VR:$cond),"SETMASK $cond",[]> {
  let hasSideEffects=1; let mayLoad=0; let mayStore=0;
}
def MASKALL : Warp32Inst<(outs),(ins),"MASKALL",[]> {
  let hasSideEffects=1; let mayLoad=0; let mayStore=0;
}
def MASKED_LOAD : Warp32Inst<(outs VR:$rd),(ins VR:$cond,WordAddress:$addr),"",
    [(set VR:$rd,(Warp32MaskedLoad VR:$cond,timm:$addr))]> {
  let isPseudo=1; let mayLoad=1; let mayStore=0;
  let Constraints="@earlyclobber $rd";
}
def MASKED_STORE : Warp32Inst<(outs),(ins VR:$data,VR:$cond,WordAddress:$addr),"",
    [(Warp32MaskedStore VR:$data,VR:$cond,timm:$addr)]> {
  let isPseudo=1; let mayLoad=0; let mayStore=1;
}
def CMP : Warp32Inst<(outs VR:$rd), (ins VR:$rs1, VR:$rs2, CompareCondition:$cc),
    "CMP.$cc $rd, $rs1, $rs2", [(set VR:$rd, (Warp32Cmp VR:$rs1, VR:$rs2, timm:$cc))]> {
  let mayLoad = 0;
  let mayStore = 0;
}
def SELECT : Warp32Inst<(outs VR:$rd), (ins VR:$cond, VR:$ontrue, VR:$onfalse),
    "SELECT $rd, $cond, $ontrue, $onfalse",
    [(set VR:$rd, (Warp32Select VR:$cond, VR:$ontrue, VR:$onfalse))]> {
  let mayLoad = 0;
  let mayStore = 0;
}
def LOAD : Warp32Inst<(outs VR:$rd), (ins WordAddress:$addr),
    "LOAD $rd, $addr", [(set VR:$rd, (Warp32Load timm:$addr))]> {
  let mayLoad = 1;
  let mayStore = 0;
}
def STORE : Warp32Inst<(outs), (ins WordAddress:$addr, VR:$src),
    "STORE $addr, $src", [(Warp32Store VR:$src, timm:$addr)]> {
  let mayLoad = 0;
  let mayStore = 1;
}
def LOADR : Warp32Inst<(outs VR:$rd), (ins VR:$base, SImm19:$off),
    "LOADR $rd, $base, $off", [(set VR:$rd, (Warp32LoadR VR:$base, timm:$off))]> {
  let mayLoad = 1;
  let mayStore = 0;
}
def STORER : Warp32Inst<(outs), (ins VR:$base, SImm19:$off, VR:$src),
    "STORER $base, $off, $src", [(Warp32StoreR VR:$src, VR:$base, timm:$off)]> {
  let mayLoad = 0;
  let mayStore = 1;
}
class Warp32Branch<string mnemonic, SDNode node> :
    Warp32Inst<(outs), (ins VR:$lhs, VR:$rhs, BranchTarget:$target),
        mnemonic # " $lhs, $rhs, $target", [(node VR:$lhs, VR:$rhs, bb:$target)]> {
  let isBranch = 1;
  let isTerminator = 1;
  let mayLoad = 0;
  let mayStore = 0;
}
def BEQ : Warp32Branch<"BEQ", Warp32BEQ>;
def BNE : Warp32Branch<"BNE", Warp32BNE>;
def JMP : Warp32Inst<(outs), (ins BranchTarget:$target),
    "BEQ V0, V0, $target", [(br bb:$target)]> {
  let isBranch = 1;
  let isTerminator = 1;
  let isBarrier = 1;
  let mayLoad = 0;
  let mayStore = 0;
}
