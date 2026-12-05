// SPDX-License-Identifier: CERN-OHL-S-2.0
//
// Generic Verilator harness for one audio block (block_render.py): streams
// 4-lane ASQ frames through the block's `i` / `o` streams at the audio rate.
//
// The Verilog top is block_render.BlockWrapper: flat ports
//   i_payload[63:0], i_valid, i_ready, o_payload[63:0], o_valid, o_ready
// (lane n = bits 16n..16n+15), parameters already tied off inside.
//
// Timing, per input frame k (`period` clocks per frame, 1250 = 48 kHz at 60 MHz):
//   i_valid is raised on the frame's first clock and held until the transfer;
//   o_ready is always 1, every output transfer is recorded with stamp k (the
//   frame it happened in). A block that answers within the same frame has
//   stamp == input index; each frame of added delay adds one.
//
// Usage: harness <in.raw> <out.raw> <period> [<tail_frames>]
//   in.raw:  n x 4 int16 little endian (in0..in3)
//   out.raw: m x (4 int16 + 1 int32 stamp)
// tail_frames: extra zero frames after the input (reverb / delay tails).

#include "Vblock.h"
#include "verilated.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s in.raw out.raw period [tail_frames]\n", argv[0]);
        return 2;
    }
    Verilated::commandArgs(argc, argv);
    const long period = atol(argv[3]);
    const long tail = argc > 4 ? atol(argv[4]) : 0;

    std::vector<int16_t> in;
    {
        FILE *f = fopen(argv[1], "rb");
        if (!f) { fprintf(stderr, "cannot read %s\n", argv[1]); return 1; }
        int16_t buf[4096];
        size_t n;
        while ((n = fread(buf, sizeof(int16_t), 4096, f)) > 0) in.insert(in.end(), buf, buf + n);
        fclose(f);
    }
    const long n_frames = (long)(in.size() / 4) + tail;

    auto *top = new Vblock;
    auto edge = [&]() {
        top->clk = 1; top->eval();
        top->clk = 0; top->eval();
    };

    top->clk = 0;
    top->rst = 1;
    top->i_valid = 0;
    top->o_ready = 1;
    top->eval();
    for (int c = 0; c < 4; c++) edge();
    top->rst = 0;
    top->eval();

    FILE *fo = fopen(argv[2], "wb");
    if (!fo) { fprintf(stderr, "cannot write %s\n", argv[2]); return 1; }
    long n_out = 0, dropped = 0;

    for (long k = 0; k < n_frames; k++) {
        uint64_t frame = 0;
        if ((size_t)(4 * k) < in.size())
            for (int l = 0; l < 4; l++)
                frame |= (uint64_t)(uint16_t)in[4 * k + l] << (16 * l);
        top->i_payload = frame;
        top->i_valid = 1;
        bool sent = false;
        for (long c = 0; c < period; c++) {
            top->eval();
            const bool i_xfer = top->i_valid && top->i_ready;
            const bool o_xfer = top->o_valid;     // o_ready is always 1
            const uint64_t o = top->o_payload;
            edge();
            if (i_xfer) { sent = true; top->i_valid = 0; }
            if (o_xfer) {
                int16_t rec[4];
                for (int l = 0; l < 4; l++) rec[l] = (int16_t)(o >> (16 * l));
                int32_t stamp = (int32_t)k;
                fwrite(rec, sizeof(int16_t), 4, fo);
                fwrite(&stamp, sizeof(int32_t), 1, fo);
                n_out++;
            }
        }
        if (!sent) { dropped++; top->i_valid = 0; }
    }
    fclose(fo);
    if (dropped)
        fprintf(stderr, "block_harness: WARNING %ld input frames not accepted within the period\n", dropped);
    printf("block_harness: %ld frames in, %ld out\n", n_frames, n_out);
    top->final();
    delete top;
    return 0;
}
