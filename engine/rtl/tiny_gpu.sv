`timescale 1ns/1ps
// Single warp, parameterized SIMD lanes, eight private 32-bit registers per lane.
// Word addresses. Memory reads are synchronous with one-cycle latency.
// One-entry instruction prefetch buffer plus one-cycle synchronous ROM response.
// LOAD adds one data writeback cycle.
module tiny_gpu #(
    parameter integer LANES = 32,
    parameter integer INSTRUCTION_WORDS = 64,
    parameter integer DATA_WORDS = 512,
    parameter integer SCRATCH_BASE = 0,
    parameter integer SCRATCH_WORDS = 0,
    parameter integer MATRIX_MACS = 32
) (
    input wire clk, input wire rst_n, input wire start,
    input wire [255:0] launch_args,
    input wire [31:0] launch_block_idx, launch_grid_dim,
    output reg busy, output reg done, output reg fault,
    output reg [31:0] pc,
    input wire [31:0] instruction,
    output wire fetch_en,
    output reg [31:0] fetch_pc,
    output wire mem_read, output wire mem_write,
    output wire [LANES-1:0] mem_lane_en,
    output wire [LANES*32-1:0] mem_addr,
    output wire [LANES*32-1:0] mem_wdata,
    input wire [LANES*32-1:0] mem_rdata
);
    localparam [3:0] LOAD=4'h1, ADD=4'h2, STORE=4'h3, BEQ=4'h4, BNE=4'h5,
                     MOVI=4'h6, SUB=4'h7, AND=4'h8, OR=4'h9, XOR=4'ha,
                     LOADR=4'hb, STORER=4'hc, CMP=4'hd, SELECT=4'he, HALT=4'hf;
    reg [31:0] regs [0:LANES-1][0:7];
    localparam [2:0] IDLE=0, WAIT_IR=1, EXEC=3, LOAD_WB=4, MMA_WAIT=5;
    reg [2:0] state;
    reg [31:0] ir;
    wire [3:0] opcode = ir[31:28];
    wire [2:0] rd = ir[27:25];
    wire [2:0] rs1 = ir[24:22];
    wire [2:0] rs2 = ir[21:19];
    wire [31:0] base = {13'b0, ir[18:0]};
    // MOVI reuses all 25 bits below rd; source fields do not apply.
    wire [31:0] immediate_value = {{7{ir[24]}}, ir[24:0]};
    localparam [31:0] ALL_LANES = 32'hffffffff >> (32-LANES);
    reg [31:0] active_mask;
    reg [255:0] context_args;
    reg [31:0] context_block_idx,context_grid_dim;
    reg [31:0] context_value;
    wire [31:0] predicate_mask;
    reg [LANES-1:0] load_mask;
    wire [2:0] ext_op=ir[18:16];
    wire is_ext=opcode==0 && ext_op>=1 && ext_op<=6;
    wire is_integer=opcode==0 && ext_op==0 && ir[15:12]==4'hc;
    wire integer_encoding_ok=(ir & 32'hf007fcff)==32'h0000c000;
    wire is_matrix=opcode==0 && ext_op==7 && ir[15:12]==4'ha;
    wire [3:0] matrix_op=ir[11:8];
    wire [1:0] matrix_chunk=ir[1:0];
    wire matrix_ready,matrix_read_ready,matrix_busy,matrix_done;
    wire [1023:0] matrix_in,matrix_out;
    wire matrix_encoding_ok = matrix_op<=2 ?
        ((ir & 32'hfe3ffffc)==(32'h0007a000 | {20'b0,matrix_op,8'b0}) && (matrix_op!=1 || matrix_chunk<2)) :
        matrix_op==3 || matrix_op==4 ? ir==(32'h0007a000 | {20'b0,matrix_op,8'b0}) :
        matrix_op==5 ? ((ir & 32'hf1fffffc)==32'h0007a500) : 1'b0;
    wire matrix_fault=state==EXEC && is_matrix &&
        (LANES!=32 || active_mask!=32'hffffffff || !matrix_encoding_ok ||
         (matrix_op==4 && !matrix_ready) || (matrix_op==5 && !matrix_read_ready));
    genvar ml;
    generate for(ml=0;ml<32;ml=ml+1) begin : matrix_lanes
        if(ml<LANES) assign matrix_in[ml*32+:32]=regs[ml][rs1];
        else assign matrix_in[ml*32+:32]=0;
    end endgenerate
    int8_matrix_unit #(.MACS(MATRIX_MACS)) matrix_engine(
        .clk(clk),.rst_n(rst_n),.cmd_valid(rst_n && busy && state==EXEC && is_matrix && !matrix_fault),
        .cmd(matrix_op),.chunk(matrix_chunk),.vector_in(matrix_in),.vector_out(matrix_out),
        .ready(matrix_ready),.read_ready(matrix_read_ready),.busy(matrix_busy),.done(matrix_done),
        .a_valid(),.b_valid(),.c_valid());
    wire is_global=opcode==0 && (ext_op==5 || ext_op==6);
    wire is_load=opcode==LOAD || opcode==LOADR || (opcode==0 && ext_op==5);
    wire is_store=opcode==STORE || opcode==STORER || (opcode==0 && ext_op==6);
    wire is_dynamic = opcode == LOADR || opcode == STORER || is_global;
    wire [2:0] address_reg = (opcode == LOADR || is_global) ? rs1 : rs2;
    wire [2:0] data_reg = (opcode==0 && ext_op==6) ? rs2 : rs1;
    // Widen before adding: negative/overflowing addresses must not wrap into RAM.
    wire signed [33:0] dynamic_sum = is_global ? $signed({4'b0,regs[0][address_reg][31:2]}) :
                                    $signed({2'b0, regs[0][address_reg]}) +
                                    $signed({{15{ir[18]}}, ir[18:0]});
    wire [LANES-1:0] dynamic_lane_ok;
    wire dynamic_address_ok = &dynamic_lane_ok;
    wire dynamic_fault = state == EXEC && is_dynamic &&
        (!dynamic_address_ok || (is_global && (|active_mask) && regs[0][address_reg][1:0]!=0));
    wire compare_fault = state == EXEC && opcode == CMP && ir[18:15] > 9;
    wire context_fault=state==EXEC && opcode==0 && ext_op==4 && ir[3:0]>10;
    wire execution_fault = dynamic_fault || compare_fault || context_fault || matrix_fault ||
        (state==EXEC && is_integer && !integer_encoding_ok);
    always @* begin
        case(ir[3:0])
            8: context_value=context_block_idx;
            9: context_value=context_grid_dim;
            10: context_value=LANES;
            default: context_value=(ir[3:0]<8) ? context_args[ir[2:0]*32 +: 32] : 0;
        endcase
    end
    wire [2:0] select_condition = ir[18:16];
    wire [31:0] effective_base = is_dynamic ? dynamic_sum[31:0] : base;
    wire load_pending = state == LOAD_WB;
    reg fetch_pending, prefetch_valid;
    reg [31:0] pending_pc, prefetch_pc, prefetch_ir;
    // Uniform warp branches: compare lane 0 only; base is an absolute instruction PC.
    wire is_branch = opcode == BEQ || opcode == BNE;
    wire branch_taken = state == EXEC && is_branch &&
                        ((opcode == BEQ && regs[0][rs1] == regs[0][rs2]) ||
                         (opcode == BNE && regs[0][rs1] != regs[0][rs2]));
    wire retiring = (state == EXEC && (opcode == ADD || opcode == SUB || opcode == MOVI ||
                       opcode == AND || opcode == OR || opcode == XOR || opcode == SELECT ||
                       (is_integer && integer_encoding_ok) ||
                       (opcode == CMP && !compare_fault) || (is_ext && ext_op!=5 && !execution_fault) || opcode == STORE ||
                       (opcode == STORER && !dynamic_fault) ||
                       (is_branch && !branch_taken) || (is_matrix && matrix_op!=4 && !matrix_fault))) ||
                    state == LOAD_WB || (state==MMA_WAIT && matrix_done);
    wire need_ir = state == WAIT_IR || retiring;
    wire take_buffer = need_ir && prefetch_valid;
    wire take_response = need_ir && !prefetch_valid && fetch_pending;
    wire next_valid = prefetch_valid || fetch_pending;
    wire [31:0] next_ir = prefetch_valid ? prefetch_ir : instruction;
    wire [31:0] next_pc = prefetch_valid ? prefetch_pc : pending_pc;
    function automatic terminal(input [31:0] word);
        reg [3:0] op;
        begin
        op=word[31:28];
        terminal = op != LOAD && op != ADD && op != SUB && op != MOVI &&
                   op != AND && op != OR && op != XOR && op != LOADR && op != STORER &&
                   op != STORE && op != BEQ && op != BNE && op != CMP && op != SELECT &&
                   !(op==0 && ((word[18:16]>=1 && word[18:16]<=6) ||
                              (word[18:16]==7 && word[15:12]==4'ha) ||
                              ((word & 32'hf007fcff)==32'h0000c000)));
        end
    endfunction
    function automatic [31:0] integer_result(input [1:0] operation,input [31:0] a,b);
        begin
            case(operation)
                0: integer_result=a*b;
                1: integer_result=(|b[31:5]) ? 0 : a<<b[4:0];
                2: integer_result=(|b[31:5]) ? 0 : a>>b[4:0];
                3: if(|b[31:5]) integer_result={32{a[31]}};
                   else integer_result=$signed(a)>>>b[4:0];
            endcase
        end
    endfunction
    function automatic [31:0] compare_integer(input [3:0] predicate, input [31:0] a,b);
        reg result;
        begin
            case(predicate)
                0: result=a==b;
                1: result=a!=b;
                2: result=$signed(a)<$signed(b);
                3: result=$signed(a)<=$signed(b);
                4: result=$signed(a)>$signed(b);
                5: result=$signed(a)>=$signed(b);
                6: result=a<b;
                7: result=a<=b;
                8: result=a>b;
                9: result=a>=b;
                default: result=0;
            endcase
            compare_integer=result ? 32'hffffffff : 0;
        end
    endfunction
    // Stop at a decoded HALT/illegal instruction, including the incoming response.
    wire stop_fetch = ((state == EXEC || state == LOAD_WB) && terminal(ir)) ||
                      (prefetch_valid && terminal(prefetch_ir)) ||
                      (fetch_pending && terminal(instruction));
    // A consumed buffer slot is available at this edge. Still reserve space
    // for any old response that cannot be dispatched directly: if both the
    // buffer and response are valid, consume/replace the buffer without issuing.
    assign fetch_en = rst_n && busy && fetch_pc < INSTRUCTION_WORDS &&
                      !branch_taken && !execution_fault && !stop_fetch &&
                      (!prefetch_valid || take_buffer) &&
                      (!fetch_pending || take_response);
    reg [2:0] load_rd;
    assign mem_read = rst_n && busy && state == EXEC && !execution_fault && (|active_mask) && is_load;
    assign mem_write = rst_n && busy && state == EXEC && !execution_fault && (|active_mask) && is_store;
    assign mem_lane_en = (mem_read || mem_write) ? active_mask[LANES-1:0] : {LANES{1'b0}};
    genvar lane;
    genvar p;
    generate for(p=0;p<32;p=p+1) begin : predicate_bits
        if(p<LANES) assign predicate_mask[p]=regs[p][rs1]!=0;
        else assign predicate_mask[p]=0;
    end endgenerate
    generate for (lane=0; lane<LANES; lane=lane+1) begin : memory_ports
        wire signed [33:0] lane_sum=dynamic_sum+lane;
        assign dynamic_lane_ok[lane]=!active_mask[lane] ||
            (lane_sum>=0 && lane_sum<DATA_WORDS &&
             !(SCRATCH_WORDS>0 && lane_sum>=SCRATCH_BASE && lane_sum<SCRATCH_BASE+SCRATCH_WORDS));
        assign mem_addr[lane*32 +: 32] = effective_base + lane;
        assign mem_wdata[lane*32 +: 32] = regs[lane][data_reg];
    end endgenerate

    integer l, r;
    always @(posedge clk) begin
        if (!rst_n) begin
            busy <= 0; done <= 0; fault <= 0; pc <= 0;
            state <= IDLE; ir <= 0; load_rd <= 0;
            active_mask <= ALL_LANES; load_mask <= 0;
            context_args<=0; context_block_idx<=0; context_grid_dim<=1;
            fetch_pc <= 0; fetch_pending <= 0; prefetch_valid <= 0;
            pending_pc <= 0; prefetch_pc <= 0; prefetch_ir <= 0;
            for (l=0; l<LANES; l=l+1)
                for (r=0; r<8; r=r+1) regs[l][r] <= 0;
        end else if (!busy) begin
            if(start) begin
                busy <= 1; done <= 0; fault <= 0; pc <= 0;
                active_mask <= ALL_LANES;
                context_args<=launch_args; context_block_idx<=launch_block_idx; context_grid_dim<=launch_grid_dim;
                state <= WAIT_IR;
                fetch_pc <= 0; fetch_pending <= 0; prefetch_valid <= 0;
            end
        end else begin
            fetch_pending <= fetch_en;
            if(fetch_en) begin
                pending_pc <= fetch_pc;
                fetch_pc <= fetch_pc + 1;
            end
            if(take_buffer) prefetch_valid <= 0;
            if(fetch_pending && !take_response) begin
                prefetch_ir <= instruction;
                prefetch_pc <= pending_pc;
                prefetch_valid <= 1;
            end
            if(need_ir) begin
                if(next_valid) begin
                    ir <= next_ir;
                    state <= EXEC;
                end else state <= WAIT_IR;
            end
            if(retiring) pc <= pc + 1;
            case(state)
                EXEC: if(execution_fault) begin
                    busy <= 0; done <= 1; fault <= 1; state <= IDLE;
                    fetch_pending <= 0; prefetch_valid <= 0;
                end else case(opcode)
                    0: if(is_matrix) begin
                        if(matrix_op==4) state<=MMA_WAIT;
                        if(matrix_op==5)
                            for(l=0;l<LANES;l=l+1) regs[l][rd]<=matrix_out[l*32+:32];
                    end else if(is_integer) begin
                        for(l=0;l<LANES;l=l+1) if(active_mask[l])
                            regs[l][rd]<=integer_result(ir[9:8],regs[l][rs1],regs[l][rs2]);
                    end else if(is_ext) begin
                        case(ext_op)
                            1: for(l=0;l<LANES;l=l+1) if(active_mask[l]) regs[l][rd] <= l;
                            2: active_mask <= predicate_mask;
                            3: active_mask <= ALL_LANES;
                            4: for(l=0;l<LANES;l=l+1) if(active_mask[l]) regs[l][rd]<=context_value;
                            5: begin load_rd<=rd; load_mask<=active_mask[LANES-1:0]; state<=LOAD_WB; end
                            6: begin end // External BRAM byte-pointer STORE.
                        endcase
                    end else begin
                        busy<=0; done<=1; fault<=1; state<=IDLE;
                        fetch_pending<=0; prefetch_valid<=0;
                    end
                    LOAD, LOADR: begin load_rd <= rd; load_mask <= active_mask[LANES-1:0]; state <= LOAD_WB; end
                    ADD: for(l=0;l<LANES;l=l+1) if(active_mask[l])
                        regs[l][rd] <= regs[l][rs1] + regs[l][rs2];
                    SUB: for(l=0;l<LANES;l=l+1) if(active_mask[l])
                        regs[l][rd] <= regs[l][rs1] - regs[l][rs2];
                    AND: for(l=0;l<LANES;l=l+1) if(active_mask[l])
                        regs[l][rd] <= regs[l][rs1] & regs[l][rs2];
                    OR: for(l=0;l<LANES;l=l+1) if(active_mask[l])
                        regs[l][rd] <= regs[l][rs1] | regs[l][rs2];
                    XOR: for(l=0;l<LANES;l=l+1) if(active_mask[l])
                        regs[l][rd] <= regs[l][rs1] ^ regs[l][rs2];
                    MOVI: for(l=0;l<LANES;l=l+1) if(active_mask[l])
                        regs[l][rd] <= immediate_value;
                    CMP: for(l=0;l<LANES;l=l+1) if(active_mask[l])
                        regs[l][rd] <= compare_integer(ir[18:15],regs[l][rs1],regs[l][rs2]);
                    SELECT: for(l=0;l<LANES;l=l+1) if(active_mask[l])
                        regs[l][rd] <= (regs[l][select_condition]!=0) ? regs[l][rs1] : regs[l][rs2];
                    STORE, STORER: begin end // External BRAM commits at this edge.
                    BEQ, BNE: if(branch_taken) begin
                        // Override all frontend capture/dispatch updates at this edge.
                        // The synchronous ROM output may still contain a wrong-path word;
                        // clearing fetch_pending prevents it from being accepted.
                        fetch_pending <= 0;
                        prefetch_valid <= 0;
                        pending_pc <= 0; prefetch_pc <= 0; prefetch_ir <= 0;
                        ir <= 0;
                        if(base < INSTRUCTION_WORDS) begin
                            pc <= base;
                            fetch_pc <= base;
                            state <= WAIT_IR;
                        end else begin
                            busy <= 0; done <= 1; fault <= 1; state <= IDLE;
                        end
                    end
                    default: begin
                        busy <= 0; done <= 1; fault <= opcode != HALT;
                        state <= IDLE;
                        fetch_pending <= 0; prefetch_valid <= 0;
                    end
                endcase
                    LOAD_WB: for(l=0;l<LANES;l=l+1) if(load_mask[l])
                    regs[l][load_rd] <= mem_rdata[l*32 +: 32];
                default: begin end
            endcase
            // Invalid fall-through cannot hang forever waiting for a blocked fetch.
            if(state == WAIT_IR && pc >= INSTRUCTION_WORDS) begin
                busy <= 0; done <= 1; fault <= 1; state <= IDLE;
                fetch_pending <= 0; prefetch_valid <= 0;
            end
        end
    end
    // synthesis translate_off
    initial begin
        if(LANES<1 || LANES>32 || DATA_WORDS < LANES || SCRATCH_BASE < 0 || SCRATCH_WORDS < 0 ||
           SCRATCH_BASE > DATA_WORDS || SCRATCH_WORDS > DATA_WORDS-SCRATCH_BASE ||
           (SCRATCH_WORDS==0 && SCRATCH_BASE!=0))
            $fatal(1,"Invalid core RAM/scratch configuration");
    end
    always @(posedge clk) if(rst_n && busy) begin
        if(need_ir && next_valid && next_pc != (retiring ? pc+1 : pc))
            $fatal(1,"Prefetch instruction order mismatch");
        if(fetch_pending && !take_response && prefetch_valid && !take_buffer)
            $fatal(1,"Prefetch buffer overflow");
    end
    // synthesis translate_on
endmodule
