`timescale 1ns/1ps
// m16n8k32 signed INT8 matrix multiply, signed INT32 accumulation modulo 2^32.
// Tile buffers are registers (multiport/broadcast), not inferred block RAM.
module int8_matrix_unit #(parameter integer MACS=32) (
    input wire clk,rst_n,cmd_valid,
    input wire [3:0] cmd,
    input wire [1:0] chunk,
    input wire [1023:0] vector_in,
    output wire [1023:0] vector_out,
    output wire ready,read_ready,
    output reg busy,done,
    output reg [3:0] a_valid,c_valid,
    output reg [1:0] b_valid
);
    localparam integer GROUPS=128/MACS;
    reg signed [7:0] a [0:511];
    reg signed [7:0] b [0:255]; // column-major: b[col*32+k]
    reg [31:0] acc [0:127];
    integer group_index,k_index;
    assign ready=(&a_valid) && (&b_valid) && (&c_valid) && !busy;
    assign read_ready=c_valid[chunk] && !busy;
    genvar lane;
    wire [MACS*16-1:0] products;
    genvar pe;
    generate for(pe=0;pe<MACS;pe=pe+1) begin : multipliers
        assign products[pe*16+:16] = $signed(a[((group_index*MACS+pe)/8)*32+k_index]) *
                                    $signed(b[((group_index*MACS+pe)%8)*32+k_index]);
    end endgenerate
    generate for(lane=0;lane<32;lane=lane+1) begin : read_vector
        assign vector_out[lane*32+:32]=acc[chunk*32+lane];
    end endgenerate
    integer i,p;
    always @(posedge clk) begin
        if(!rst_n) begin
            a_valid<=0;b_valid<=0;c_valid<=0;busy<=0;done<=0;
            group_index<=0;k_index<=0;
        end else begin
            done<=0;
            if(busy) begin
                for(p=0;p<MACS;p=p+1)
                    acc[group_index*MACS+p] <= $signed(acc[group_index*MACS+p]) + $signed(products[p*16+:16]);
                if(k_index==31) begin
                    k_index<=0;
                    if(group_index==GROUPS-1) begin busy<=0;done<=1;end
                    else group_index<=group_index+1;
                end else k_index<=k_index+1;
            end else if(cmd_valid) begin
                case(cmd)
                    0: begin
                        for(i=0;i<128;i=i+1) a[chunk*128+i]<=vector_in[i*8+:8];
                        a_valid[chunk]<=1;
                    end
                    1: if(chunk<2) begin
                        for(i=0;i<128;i=i+1) b[chunk*128+i]<=vector_in[i*8+:8];
                        b_valid[chunk]<=1;
                    end
                    2: begin
                        for(i=0;i<32;i=i+1) acc[chunk*32+i]<=vector_in[i*32+:32];
                        c_valid[chunk]<=1;
                    end
                    3: begin
                        for(i=0;i<128;i=i+1) acc[i]<=0;
                        c_valid<=4'hf;
                    end
                    4: if(ready) begin busy<=1;group_index<=0;k_index<=0;end
                    default: begin end // READ is combinational; illegal commands do nothing.
                endcase
            end
        end
    end
    // synthesis translate_off
    initial if(MACS<1 || MACS>128 || (MACS & (MACS-1))!=0)
        $fatal(1,"MATRIX_MACS must be a power of two in 1..128");
    // synthesis translate_on
endmodule
