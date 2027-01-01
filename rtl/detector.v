// Streaming telemetry anomaly detector: integer features + boosted trees.
// One sample per clock while s_ready; after s_last the trees are walked
// sequentially (TREES*(2*DEPTH+2) clocks) and m_valid pulses with the score.
`include "params.vh"
module detector (
    input  wire               clk,
    input  wire               rst,
    input  wire               s_valid,
    output wire               s_ready,
    input  wire signed [23:0] s_value,
    input  wire        [15:0] s_gap,      // seconds since previous sample
    input  wire               s_last,
    input  wire        [3:0]  s_channel,
    input  wire        [3:0]  s_sampling,
    output reg                m_valid,
    output reg  signed [23:0] m_score,
    output reg                m_anomaly
);
    localparam INNER = (1 << `DEPTH) - 1;
    localparam OUTER = (1 << `DEPTH);
    localparam IDLE = 2'd0, RELATE = 2'd1, WALK = 2'd2;

    // 8*log2: exponent and three mantissa bits (priority encoder).
    function [9:0] lg(input [39:0] x);
        integer i;
        reg [5:0] msb;
        reg [42:0] shifted;
        begin
            msb = 0;
            for (i = 0; i < 40; i = i + 1) if (x[i]) msb = i[5:0];
            shifted = {x, 3'b000} >> msb;
            lg = (x == 0) ? 10'd0 : {1'b0, msb + 6'd1, shifted[2:0]};
        end
    endfunction

    function [9:0] rel(input [10:0] a, input [10:0] b);
        reg signed [12:0] r;
        begin
            r = $signed({2'b00, a}) - $signed({2'b00, b}) + 13'sd512;
            rel = r < 0 ? 10'd0 : (r > 13'sd1023 ? 10'd1023 : r[9:0]);
        end
    endfunction

    // ---------------- streaming statistics ----------------
    (* fsm_encoding = "none" *) reg [1:0] state;
    reg [15:0] n, flat, run, best_run, zrun, best_zrun, turns, max_gap;
    reg signed [23:0] low, high, previous;
    reg signed [24:0] diff;
    reg [39:0] total, total2;
    reg [25:0] biggest, biggest2;
    (* fsm_encoding = "none" *) reg [1:0] sign;  // 00 none, 01 rising, 10 falling
    reg [3:0] channel, sampling;

    wire signed [24:0] d = s_value - previous;
    wire [25:0] ad = d < 0 ? -d : d;
    wire signed [25:0] dd = d - diff;
    wire [25:0] add = dd < 0 ? -dd : dd;
    wire is_flat = ad <= 26'd1;
    wire take = s_valid && s_ready;
    assign s_ready = (state == IDLE);

    wire [15:0] zrun_next = (s_value == 0) ? zrun + 16'd1 : 16'd0;
    wire [15:0] run_next = is_flat ? run + 16'd1 : 16'd0;

    function [23:0] magnitude(input signed [23:0] v);
        magnitude = v < 0 ? -v : v;
    endfunction

    // ---------------- feature and model memories ----------------
    reg [9:0] f [0:23];
    reg [15:0] nodes [0:`TREES*INNER-1];   // {1'b0, feature[4:0], threshold[9:0]}
    reg signed [15:0] leaves [0:`TREES*OUTER-1];
    initial begin
        $readmemh("nodes.hex", nodes);
        $readmemh("leaves.hex", leaves);
    end

    reg [15:0] tree, index, level;
    reg [15:0] node_base, leaf_base;  // first word of the current tree
    reg [15:0] node_q;
    reg signed [15:0] leaf_q;
    reg signed [23:0] score;
    // 0 root address, 1 select feature, 2 compare and address child, 3 add leaf.
    // Feature selection and comparison are split to shorten the critical path.
    (* fsm_encoding = "none" *) reg [1:0] phase;
    reg [9:0] feature_q, threshold_q;
    wire go_right = feature_q > threshold_q;
    wire [15:0] child = 2 * index + 16'd1 + {15'd0, go_right};
    wire signed [23:0] summed = score + leaf_q;

    // synchronous ROM reads (block RAM friendly)
    wire [15:0] node_addr = (phase == 2'd2) ? node_base + child : node_base;
    wire [15:0] leaf_addr = leaf_base + child - INNER;
    always @(posedge clk) begin
        node_q <= nodes[node_addr];
        leaf_q <= leaves[leaf_addr];
    end

    integer k;
    always @(posedge clk) begin
        m_valid <= 1'b0;
        if (rst) begin
            state <= IDLE;
            n <= 0;
        end else case (state)
        IDLE: if (take) begin
            zrun <= n == 0 ? {15'd0, s_value == 0} : zrun_next;
            previous <= s_value;
            if (n == 0) begin
                channel <= s_channel;
                sampling <= s_sampling;
                low <= s_value;
                high <= s_value;
                best_zrun <= {15'd0, s_value == 0};
                {total, total2, biggest, biggest2} <= 0;
                {flat, run, best_run, turns, max_gap} <= 0;
                diff <= 0;
                sign <= 0;
            end else begin
                if (s_value < low) low <= s_value;
                if (s_value > high) high <= s_value;
                if (zrun_next > best_zrun) best_zrun <= zrun_next;
                total <= total + ad;
                if (ad > biggest) biggest <= ad;
                if (s_gap > max_gap) max_gap <= s_gap;
                run <= run_next;
                if (is_flat) flat <= flat + 16'd1;
                if (run_next > best_run) best_run <= run_next;
                if (n > 1) begin
                    total2 <= total2 + add;
                    if (add > biggest2) biggest2 <= add;
                end
                if (d != 0) begin
                    if (sign != 0 && (sign == 2'b01) != (d > 0)) turns <= turns + 16'd1;
                    sign <= d > 0 ? 2'b01 : 2'b10;
                end
                diff <= d;
            end
            n <= n + 16'd1;
            if (s_last) begin
                state <= RELATE;
                level <= 0;
            end
        end
        RELATE: if (level == 0) begin
            f[0] <= channel;
            f[1] <= sampling;
            f[2] <= lg(n);
            f[3] <= lg($signed({high[23], high}) - $signed({low[23], low}));
            f[4] <= lg(total);
            f[5] <= lg(biggest);
            f[6] <= lg(total2);
            f[7] <= lg(biggest2);
            f[8] <= lg(flat);
            f[9] <= lg(best_run);
            f[10] <= lg(best_zrun);
            f[11] <= lg(turns);
            f[12] <= lg(max_gap);
            f[13] <= lg(magnitude(high));
            f[14] <= lg(magnitude(low));
            level <= 1;
        end else begin
            f[15] <= rel(f[5], f[3]);
            f[16] <= rel(f[4], f[3] + f[2]);
            f[17] <= rel(f[6], f[4]);
            f[18] <= rel(f[7], f[5]);
            f[19] <= rel(f[8], f[2]);
            f[20] <= rel(f[9], f[2]);
            f[21] <= rel(f[11], f[2]);
            f[22] <= rel(f[10], f[2]);
            f[23] <= rel(f[5] + f[2], f[4]);
            state <= WALK;
            tree <= 0;
            index <= 0;
            level <= 0;
            phase <= 0;
            score <= `BASE;
            node_base <= 0;
            leaf_base <= 0;
        end
        WALK: case (phase)
            2'd0: phase <= 2'd1;
            2'd1: begin
                feature_q <= f[node_q[14:10]];
                threshold_q <= node_q[9:0];
                phase <= 2'd2;
            end
            2'd2: begin
                index <= child;
                if (level == `DEPTH - 1) phase <= 2'd3;
                else begin
                    level <= level + 16'd1;
                    phase <= 2'd1;
                end
            end
            default: begin
                score <= summed;
                index <= 0;
                level <= 0;
                phase <= 2'd0;
                node_base <= node_base + INNER;
                leaf_base <= leaf_base + OUTER;
                if (tree == `TREES - 1) begin
                    m_valid <= 1'b1;
                    m_score <= summed;
                    m_anomaly <= summed >= `THRESHOLD;
                    state <= IDLE;
                    n <= 0;
                end else tree <= tree + 16'd1;
            end
        endcase
        default: state <= IDLE;
        endcase
    end
endmodule
