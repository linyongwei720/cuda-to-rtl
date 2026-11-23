// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#pragma once
#include "llvm/MC/MCRegister.h"
#define GET_REGINFO_ENUM
#include "Warp32GenRegisterInfo.inc"
#define GET_INSTRINFO_ENUM
#include "Warp32GenInstrInfo.inc"
#define GET_SUBTARGETINFO_ENUM
#include "Warp32GenSubtargetInfo.inc"
