# 本文件与 snapshots/vector_add.s 的 31 条指令完全一致，仅增加注释。
# bid = blockIdx.x; base = bid * 32; A/B/C 是字节地址。
SREG V1, 8          # 01: V1 <- bid，向所有 lane 广播
ADD V1, V1, V1      # 02: bid * 2
ADD V1, V1, V1      # 03: bid * 4
ADD V1, V1, V1      # 04: bid * 8
ADD V1, V1, V1      # 05: bid * 16
ADD V1, V1, V1      # 06: V1 <- base = bid * 32，单位是元素
LANEID V2           # 07: V2 <- [0,1,...,31]
ADD V2, V1, V2      # 08: V2 <- 每条 lane 的索引 i
SREG V3, 3          # 09: V3 <- 参数 n
CMP.ULT V2, V2, V3  # 10: V2 <- i<n ? 0xffffffff : 0，覆盖旧索引
ADD V1, V1, V1      # 11: base * 2
ADD V1, V1, V1      # 12: V1 <- base * 4，改为字节偏移
SREG V3, 1          # 13: V3 <- B
ADD V3, V3, V1      # 14: V3 <- B + 4*base
MOVI V4, 0          # 15: 清零所有 lane，保证无效 LOAD 结果为零
SETMASK V2          # 16: active_mask <- V2 各 lane 非零判断
LOADG V4, V3        # 17: 有效 lane 读取 b[base+lane] 到 V4
MASKALL             # 18: 恢复全部 lane 活跃；V2 的条件仍保留
SREG V3, 0          # 19: V3 <- A，复用已经不需要的 B 地址
ADD V3, V3, V1      # 20: V3 <- A + 4*base
MOVI V5, 0          # 21: 清零所有 lane 的 a 结果寄存器
SETMASK V2          # 22: 只启用有效 lane
LOADG V5, V3        # 23: 有效 lane 读取 a[base+lane] 到 V5
MASKALL             # 24: 恢复全部 lane 活跃
ADD V3, V5, V4      # 25: V3 <- a[i]+b[i]，32 位回绕加法
SREG V4, 2          # 26: V4 <- C，b 的旧值已用完
ADD V1, V4, V1      # 27: V1 <- C + 4*base
SETMASK V2          # 28: 再次屏蔽越界 lane
STOREG V1, V3       # 29: 将 V3 写入 V1 指定的连续地址
MASKALL             # 30: 恢复全部 lane 活跃
HALT                # 31: 结束当前 block
