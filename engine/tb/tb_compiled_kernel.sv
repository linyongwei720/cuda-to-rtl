`timescale 1ns/1ps
// External program runner. No instructions or expected vector values are hardcoded.
module tb_compiled_kernel #(
    parameter integer LANES=32, INSTRUCTION_WORDS=64, DATA_WORDS=512,
    parameter integer SCRATCH_BASE=0, SCRATCH_WORDS=0, MATRIX_MACS=32
);
    reg clk=0, rst_n=0, start=0;
    reg [255:0] launch_args=0;
    reg [31:0] launch_block_idx=0,launch_grid_dim=1;
    wire busy, done, fault, fetch_en, mem_read, mem_write;
    wire [31:0] pc, fetch_pc, instruction;
    wire [LANES-1:0] mem_lane_en;
    wire [LANES*32-1:0] mem_addr, mem_wdata, mem_rdata;
    reg host_en=0, host_we=0;
    reg [31:0] host_addr=0, host_wdata=0;
    wire [31:0] host_rdata;
    reg [31:0] initial_words[0:DATA_WORDS-1];
    reg [31:0] expected_words[0:DATA_WORDS-1];
    reg [31:0] check_mask[0:DATA_WORDS-1];
    reg [31:0] output_mask[0:DATA_WORDS-1];
    string program_file, initial_file, expected_file, check_file, output_file;
    string result_file, wave_file, arguments_file;
    reg [31:0] argument_words[0:7];
    integer blocks,block_index=0,block_start,read_start,write_start;
    integer runtime_mode=0;
    integer timeout_cycles, expected_cycles, cycles=0;
    integer fetches=0, reads=0, writes=0, checked_words=0, output_words=0, fd;
    integer branches=0, taken_branches=0, flush_checks=0;
    integer squashed_stores=0, squashed_halts=0;
    integer dynamic_reads=0, dynamic_writes=0;
    integer lane_reads=0,lane_writes=0;
    integer frontend_waits=0,frontend_refills=0,frontend_writebacks=0;
    integer matrix_starts=0,matrix_completed=0,matrix_mac_cycles=0,matrix_wait_cycles=0;
    integer wait_start,refill_start,writeback_start;
    wire [LANES-1:0] bank_read_en,bank_write_en;
    reg [31:0] branch_target;
    tiny_gpu #(.LANES(LANES), .INSTRUCTION_WORDS(INSTRUCTION_WORDS), .DATA_WORDS(DATA_WORDS),
               .SCRATCH_BASE(SCRATCH_BASE), .SCRATCH_WORDS(SCRATCH_WORDS),.MATRIX_MACS(MATRIX_MACS)) dut(.*);
    sync_instruction_rom #(.DEPTH(INSTRUCTION_WORDS), .INIT_FILE("")) instruction_memory(
        .clk(clk), .fetch_en(fetch_en), .pc(fetch_pc), .instruction(instruction)
    );
    banked_bram #(.LANES(LANES), .BANK_DEPTH(DATA_WORDS/LANES)) memory(.mem_write_lane_en(mem_lane_en),.mem_write_addr(mem_addr),.*);
    generate for(genvar b=0;b<LANES;b=b+1) begin : bank_observation
        assign bank_read_en[b]=memory.banks[b].gpu_read_en;
        assign bank_write_en[b]=memory.banks[b].gpu_write_en;
    end endgenerate
    always #5 clk=~clk;
    always @(posedge clk) begin
        if(rst_n && busy) begin
            if(dut.state==dut.WAIT_IR) frontend_waits=frontend_waits+1;
            if(dut.take_buffer && fetch_en) frontend_refills=frontend_refills+1;
            if(dut.state==dut.LOAD_WB) frontend_writebacks=frontend_writebacks+1;
            if(dut.matrix_engine.cmd_valid && dut.matrix_op==4) begin
                matrix_starts=matrix_starts+1;
                $display("MATRIX_START block=%0d pc=%0d cycle=%0d",block_index,pc,cycles+1);
            end
            if(dut.matrix_busy) matrix_mac_cycles=matrix_mac_cycles+1;
            if(dut.state==dut.MMA_WAIT) begin
                matrix_wait_cycles=matrix_wait_cycles+1;
                if(mem_read || mem_write || dut.ir!==instruction_memory.words[pc]) $fatal(1,"MMA wait side effect or PC/IR corruption");
                if(dut.matrix_done) begin
                    matrix_completed=matrix_completed+1;
                    $display("MATRIX_DONE block=%0d pc=%0d cycle=%0d",block_index,pc,cycles+1);
                end
            end
        end
        for(integer b=0;b<LANES;b=b+1) begin : observe_lane
            integer lane_index;
            lane_index=(b-(mem_addr[31:0] & (LANES-1))) & (LANES-1);
            if(bank_read_en[b] !== (mem_read && mem_lane_en[lane_index]) ||
               bank_write_en[b] !== (mem_write && mem_lane_en[lane_index]))
                $fatal(1,"Bank enable mismatch");
            if(bank_read_en[b] || bank_write_en[b]) begin
                if(!dut.active_mask[lane_index]) $fatal(1,"Inactive lane accessed BRAM");
                if(bank_read_en[b]) lane_reads=lane_reads+1;
                if(bank_write_en[b]) lane_writes=lane_writes+1;
                $display("LANE_MEMORY block=%0d pc=%0d write=%0d lane=%0d address=%0d",block_index,pc,bank_write_en[b],
                         lane_index,mem_addr[lane_index*32 +: 32]);
            end
        end
        if(host_en && busy) $fatal(1,"Host port used while GPU busy");
        if(fetch_en) fetches <= fetches+1;
        if(mem_read) reads <= reads+1;
        if(mem_write) writes <= writes+1;
        if((mem_read || mem_write) && dut.is_dynamic) begin
            if(mem_read) dynamic_reads=dynamic_reads+1;
            if(mem_write) dynamic_writes=dynamic_writes+1;
            $display("DYNAMIC pc=%0d write=%0d base=%0d offset=%0d address=%0d",
                pc,mem_write,dut.regs[0][dut.address_reg],(dut.is_global ? 0 : $signed(dut.ir[18:0])),dut.effective_base);
        end
        if(rst_n && busy && dut.state==dut.EXEC) begin
            if(pc>=INSTRUCTION_WORDS || dut.ir!==instruction_memory.words[pc])
                $fatal(1,"Executed instruction differs from ROM at pc=%0d",pc);
            if(dut.is_branch) branches=branches+1;
            if(dut.branch_taken) begin
                taken_branches=taken_branches+1;
                branch_target=dut.base;
                if(fetch_en || mem_read || mem_write)
                    $fatal(1,"Taken branch issued speculative fetch/data request");
                if(dut.prefetch_valid) begin
                    if(dut.prefetch_ir[31:28]==4'h3 || dut.prefetch_ir[31:28]==4'hc) squashed_stores=squashed_stores+1;
                    if(dut.prefetch_ir[31:28]==4'hf) squashed_halts=squashed_halts+1;
                end
                if(dut.fetch_pending) begin
                    if(instruction[31:28]==4'h3 || instruction[31:28]==4'hc) squashed_stores=squashed_stores+1;
                    if(instruction[31:28]==4'hf) squashed_halts=squashed_halts+1;
                end
                $display("BRANCH cycle=%0d pc=%0d target=%0d pending=%0d buffered=%0d",
                    cycles+1,pc,branch_target,dut.fetch_pending,dut.prefetch_valid);
                #1;
                if(dut.fetch_pending!==0 || dut.prefetch_valid!==0 || dut.ir!==0 ||
                   pc!==branch_target || fetch_pc!==branch_target || dut.state!==dut.WAIT_IR)
                    $fatal(1,"Taken branch failed to flush/redirect frontend");
                flush_checks=flush_checks+1;
            end
        end
    end
    task automatic require_file(input string path);
        integer handle;
        begin
            handle=$fopen(path,"r");
            if(!handle) $fatal(1,"Cannot open input file: %s",path);
            $fclose(handle);
        end
    endtask
    initial begin
        if($value$plusargs("runtime_mode=%d",runtime_mode)) begin end
        if(LANES!=32 || DATA_WORDS%LANES!=0) $fatal(1,"Invalid runner memory configuration");
        if(!$value$plusargs("program=%s",program_file) ||
           !$value$plusargs("initial=%s",initial_file) ||
           !$value$plusargs("expected=%s",expected_file) ||
           !$value$plusargs("check_mask=%s",check_file) ||
           !$value$plusargs("output_mask=%s",output_file) ||
           !$value$plusargs("result=%s",result_file) ||
           !$value$plusargs("wave=%s",wave_file) ||
           !$value$plusargs("timeout=%d",timeout_cycles) ||
           !$value$plusargs("expected_cycles=%d",expected_cycles) ||
           !$value$plusargs("arguments=%s",arguments_file) || !$value$plusargs("blocks=%d",blocks))
            $fatal(1,"Missing required runner argument");
        if(timeout_cycles<1 || expected_cycles<0 || blocks<1 || blocks>32768) $fatal(1,"Invalid cycle limits");
        require_file(program_file); require_file(initial_file); require_file(expected_file);
        require_file(check_file); require_file(output_file);
        require_file(arguments_file);$readmemh(arguments_file,argument_words);
        for(integer a=0;a<8;a=a+1) begin
            if((^argument_words[a])===1'bx) $fatal(1,"Incomplete launch arguments");
            launch_args[a*32 +: 32]=argument_words[a];
        end
        launch_grid_dim=blocks;
        $readmemh(program_file,instruction_memory.words);
        $readmemh(initial_file,initial_words);
        $readmemh(expected_file,expected_words);
        $readmemh(check_file,check_mask);
        $readmemh(output_file,output_mask);
        for(integer i=0;i<INSTRUCTION_WORDS;i=i+1)
            if((^instruction_memory.words[i])===1'bx) $fatal(1,"Incomplete program image");
        for(integer i=0;i<DATA_WORDS;i=i+1)
            if((^initial_words[i])===1'bx || (^expected_words[i])===1'bx ||
               (check_mask[i]!==0 && check_mask[i]!==1) ||
               (output_mask[i]!==0 && output_mask[i]!==1))
                $fatal(1,"Incomplete/invalid data image at %0d",i);
        $dumpfile(wave_file);
        $dumpvars(0,tb_compiled_kernel);
        repeat(2) @(negedge clk);
        if(busy!==0 || done!==0 || fault!==0) $fatal(1,"Reset failed");
        rst_n=1;
        // All data, including guard sentinels, is uploaded through synchronous host writes.
        for(integer i=0;i<DATA_WORDS;i=i+1) begin
            @(negedge clk);
            host_en=1; host_we=1; host_addr=i; host_wdata=initial_words[i];
            @(posedge clk); #1;
        end
        for(block_index=0;block_index<blocks;block_index=block_index+1) begin
            if(block_index>0) begin
                @(negedge clk);rst_n=0;
                repeat(2) @(negedge clk);
                rst_n=1;
            end
            launch_block_idx=block_index;
            block_start=cycles;read_start=lane_reads;write_start=lane_writes;
            wait_start=frontend_waits;refill_start=frontend_refills;writeback_start=frontend_writebacks;
            @(negedge clk); host_en=0; host_we=0; start=1;
            @(posedge clk); #1;
            if(busy!==1 || dut.context_block_idx!==block_index || dut.context_grid_dim!==blocks || dut.context_args!==launch_args)
                $fatal(1,"Start/context not accepted");
            for(integer l=0;l<LANES;l=l+1) for(integer r=0;r<8;r=r+1)
                if(dut.regs[l][r]!==0) $fatal(1,"Block registers were not reset");
            @(negedge clk); start=0;
            // Startup/reset/host cycles excluded; total counts only active launch cycles.
            while(done!==1 && cycles<timeout_cycles) begin
                @(posedge clk); #1;cycles=cycles+1;
                if(fault!==0) $fatal(1,"GPU fault at pc=%0d cycle=%0d block=%0d",pc,cycles,block_index);
            end
            if(done!==1 || busy!==0) $fatal(1,"GPU timeout after %0d cycles",cycles);
            $display("BLOCK index=%0d cycles=%0d lane_reads=%0d lane_writes=%0d",block_index,cycles-block_start,
                     lane_reads-read_start,lane_writes-write_start);
            $display("FRONTEND_BLOCK index=%0d waits=%0d refills=%0d load_wb=%0d",block_index,
                     frontend_waits-wait_start,frontend_refills-refill_start,frontend_writebacks-writeback_start);
            repeat(3) begin
                @(posedge clk); #1;
                if(done!==1 || busy!==0 || fault!==0 || fetch_en || mem_read || mem_write)
                    $fatal(1,"Unstable completion state");
            end
        end
        if(expected_cycles!=0 && cycles!=expected_cycles)
            $fatal(1,"Cycle mismatch: got %0d expected %0d",cycles,expected_cycles);
        fd=$fopen(result_file,"w");
        if(!fd) $fatal(1,"Cannot create result file");
        for(integer i=0;i<DATA_WORDS;i=i+1) begin
            @(negedge clk); host_en=1; host_we=0; host_addr=i;
            @(posedge clk); #1;
            $fdisplay(fd,"%08x",host_rdata);
            if(check_mask[i]) begin
                checked_words=checked_words+1;
                if(host_rdata!==expected_words[i])
                    $fatal(1,"Output/guard mismatch address=%0d got=%08x expected=%08x",
                           i,host_rdata,expected_words[i]);
            end
            if(output_mask[i]) begin
                output_words=output_words+1;
                $display("OUTPUT word[%0d]=%0d (0x%08x)",i,host_rdata,host_rdata);
            end
        end
        @(negedge clk); host_en=0;
        $fclose(fd);
        if(output_words==0 && runtime_mode==0) $fatal(1,"No outputs checked");
        $display("MATRIX_COUNTS starts=%0d completed=%0d mac_cycles=%0d wait_cycles=%0d",matrix_starts,matrix_completed,matrix_mac_cycles,matrix_wait_cycles);
        $display("RESULT PASS cycles=%0d outputs=%0d checked=%0d fetches=%0d reads=%0d writes=%0d",
                 cycles,output_words,checked_words,fetches,reads,writes);
        $display("BRANCHES total=%0d taken=%0d flushes=%0d squashed_stores=%0d squashed_halts=%0d",
                 branches,taken_branches,flush_checks,squashed_stores,squashed_halts);
        $display("DYNAMIC_MEMORY reads=%0d writes=%0d",dynamic_reads,dynamic_writes);
        $display("LANE_COUNTS reads=%0d writes=%0d",lane_reads,lane_writes);
        $finish;
    end
endmodule
