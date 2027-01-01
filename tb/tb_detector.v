`timescale 1ns/1ps
// Streams every segment from stimulus.txt and writes score, latency, features.
module tb_detector;
    reg clk = 0, rst = 1, s_valid = 0, s_last = 0;
    reg signed [23:0] s_value = 0;
    reg [15:0] s_gap = 0;
    reg [3:0] s_channel = 0, s_sampling = 0;
    wire s_ready, m_valid, m_anomaly;
    wire signed [23:0] m_score;
    detector dut (.*);
    always #5 clk = ~clk;

    integer in, out, segment, value, gap, last, channel, sampling, cycles, k;
    initial begin
        in = $fopen("stimulus.txt", "r");
        out = $fopen("response.txt", "w");
        repeat (3) @(negedge clk);
        rst = 0;
        while ($fscanf(in, "%d %d %d %d %d %d\n",
                       segment, channel, sampling, value, gap, last) == 6) begin
            while (!s_ready) @(negedge clk);
            s_valid = 1; s_value = value; s_gap = gap; s_last = last[0];
            s_channel = channel; s_sampling = sampling;
            @(negedge clk);
            s_valid = 0;
            if (last) begin
                cycles = 1;
                while (!m_valid) begin @(negedge clk); cycles = cycles + 1; end
                $fwrite(out, "%0d %0d %0d %0d", segment, $signed(m_score), m_anomaly, cycles);
                for (k = 0; k < 24; k = k + 1) $fwrite(out, " %0d", dut.f[k]);
                $fwrite(out, "\n");
            end
        end
        $fclose(out);
        $finish;
    end
endmodule
