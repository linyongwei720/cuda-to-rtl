`timescale 1ns/1ps
// LANES power-of-two banks, one synchronous GPU port per bank.
// Consecutive vector addresses visit every bank exactly once, even unaligned.
// Host port is a second synchronous port for upload/download while GPU is idle.
module banked_bram #(
    parameter integer LANES=32,
    parameter integer BANK_DEPTH=256,
    parameter integer BANK_BITS=(LANES>1 ? $clog2(LANES) : 1),
    parameter integer RW_OVERLAP=0
) (
    input wire clk,
    input wire mem_read, mem_write,
    input wire [LANES-1:0] mem_lane_en,
    input wire [LANES*32-1:0] mem_addr, mem_wdata,
    output wire [LANES*32-1:0] mem_rdata,
    input wire [LANES-1:0] mem_write_lane_en,
    input wire [LANES*32-1:0] mem_write_addr,
    input wire host_en, host_we,
    input wire [31:0] host_addr, host_wdata,
    output wire [31:0] host_rdata
);
    localparam integer MASK=LANES-1;
    reg [BANK_BITS-1:0] read_rotation, host_bank;
    wire [31:0] bank_q [0:LANES-1];
    wire [31:0] host_q [0:LANES-1];
    always @(posedge clk) begin
        if(mem_read) read_rotation <= mem_addr[31:0] & MASK;
        if(host_en) host_bank <= host_addr & MASK;
    end
    assign host_rdata=host_q[host_bank];
    genvar b;
    generate for(b=0;b<LANES;b=b+1) begin : banks
        // No array reset: preserves FPGA block-RAM inference.
        (* ram_style="block", ramstyle="M20K" *) reg [31:0] ram [0:BANK_DEPTH-1];
        reg [31:0] gpu_q, cpu_q;
        wire [BANK_BITS-1:0] source_lane=(b-(mem_addr[31:0] & MASK)) & MASK;
        wire [31:0] word_addr=mem_addr[source_lane*32 +: 32];
        wire [31:0] write_data=mem_wdata[source_lane*32 +: 32];
        wire gpu_read_en=mem_read && mem_lane_en[source_lane];
        wire gpu_write_en=!RW_OVERLAP && mem_write && mem_lane_en[source_lane];
        wire [BANK_BITS-1:0] write_lane=(b-(mem_write_addr[31:0] & MASK)) & MASK;
        wire [31:0] second_word=mem_write_addr[write_lane*32+:32];
        wire [31:0] second_data=mem_wdata[write_lane*32+:32];
        wire second_write=RW_OVERLAP && mem_write && mem_write_lane_en[write_lane];
        wire vector_write=RW_OVERLAP && mem_write;
        wire host_selected=host_en && ((host_addr & MASK)==b);
        wire port_write=vector_write ? second_write : host_selected && host_we;
        wire [31:0] port_word=vector_write ? second_word : host_addr;
        wire [31:0] port_data=vector_write ? second_data : host_wdata;
        if(RW_OVERLAP) begin : read_only_gpu_port
            always @(posedge clk) if(gpu_read_en) gpu_q <= ram[word_addr / LANES];
        end else begin : read_write_gpu_port
            always @(posedge clk) begin
                if(gpu_write_en) ram[word_addr / LANES] <= write_data;
                if(gpu_read_en) gpu_q <= ram[word_addr / LANES];
            end
        end
        always @(posedge clk) begin
            if(port_write) ram[port_word / LANES] <= port_data;
            if(!vector_write && host_selected && !host_we) cpu_q <= ram[host_addr / LANES];
        end
        assign bank_q[b]=gpu_q;
        assign host_q[b]=cpu_q;
        assign mem_rdata[b*32 +: 32]=bank_q[(read_rotation+b) & MASK];
    end endgenerate
    // synthesis translate_off
    initial begin
        if((RW_OVERLAP!=0 && RW_OVERLAP!=1) || LANES<1 || (LANES & (LANES-1))!=0 || BANK_DEPTH<1)
            $fatal(1,"LANES must be a power of two; BANK_DEPTH must be positive");
    end
    always @(posedge clk) begin
        if(host_en && (mem_read || mem_write))
            $fatal(1,"Host access requires GPU memory idle");
        if(!RW_OVERLAP && mem_read && mem_write) $fatal(1,"Simultaneous GPU read/write unsupported");
        if(host_en && host_addr>=LANES*BANK_DEPTH) $fatal(1,"Host address out of range");
        if(mem_read || (!RW_OVERLAP && mem_write))
            for(integer l=0;l<LANES;l=l+1) begin
                if(mem_lane_en[l] && mem_addr[l*32 +: 32]>=LANES*BANK_DEPTH)
                    $fatal(1,"GPU address out of range");
                if(mem_addr[l*32 +: 32] != mem_addr[31:0]+l)
                    $fatal(1,"Only contiguous vectors are supported");
            end
        if(RW_OVERLAP && mem_write)
            for(integer l=0;l<LANES;l=l+1) begin
                if(mem_write_lane_en[l] && mem_write_addr[l*32+:32]>=LANES*BANK_DEPTH)
                    $fatal(1,"GPU write address out of range");
                if(mem_write_addr[l*32+:32]!=mem_write_addr[31:0]+l)
                    $fatal(1,"Only contiguous write vectors are supported");
                for(integer r=0;r<LANES;r=r+1)
                    if(mem_read && mem_lane_en[r] && mem_write_lane_en[l] && mem_write_addr[l*32+:32]==mem_addr[r*32+:32])
                        $fatal(1,"Mixed-port same-word collision must be serialized");
            end
    end
    // synthesis translate_on
endmodule
