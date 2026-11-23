`timescale 1ns/1ps
// Synchronous read-only instruction storage; no reset on array/output.
// INIT_FILE is loaded at FPGA configuration by supporting synthesis tools.
module sync_instruction_rom #(
    parameter integer DEPTH=64,
    parameter INIT_FILE="programs/vector_add_32.hex"
) (
    input wire clk, fetch_en,
    input wire [31:0] pc,
    output reg [31:0] instruction
);
    localparam integer ADDR_BITS=(DEPTH>1 ? $clog2(DEPTH) : 1);
    (* ram_style="block", rom_style="block", ramstyle="M20K" *)
    reg [31:0] words [0:DEPTH-1];
    initial begin
        if(INIT_FILE!="") $readmemh(INIT_FILE, words);
    end
    always @(posedge clk) begin
        if(fetch_en) instruction <= words[pc[ADDR_BITS-1:0]];
    end
    // synthesis translate_off
    initial if(DEPTH<1) $fatal(1,"Instruction ROM DEPTH must be positive");
    always @(posedge clk)
        if(fetch_en && pc>=DEPTH) $fatal(1,"Instruction PC out of range");
    // synthesis translate_on
endmodule
