// SPDX-License-Identifier: CERN-OHL-S-2.0
//
// Generic Verilator harness for one audio block (block_render.py): streams
// 4-lane ASQ frames through the block's `i` / `o` streams at the audio rate.
//
// The Verilog top is block_render.BlockWrapper: flat ports
//   i_payload[63:0], i_valid, i_ready, o_payload[63:0], o_valid, o_ready
// (lane n = bits 16n..16n+15), parameters already tied off inside.
//
// Timing, per input frame k (`period` clocks per frame, 1250 = 48 kHz at 60 MHz),
// modelled on EurorackPmod's codec FIFOs (both depth 4):
//   at the start of the frame, input frame k goes into the ADC FIFO (dropped
//   when full) which feeds `i`; `o` fills the DAC FIFO (o_ready = not full);
//   at the end of the frame the codec takes one frame out of the DAC FIFO and
//   it is recorded with stamp k. A block that answers within the same frame
//   has stamp == input index; each frame of added delay adds one. Bursty
//   blocks (STFT overlap-add) are paced by DAC backpressure as on hardware.
//   The codec's own conversion / FIFO crossing latency is not modelled (lab).

// Usage: harness <in.raw> <out.raw> <period> [<tail_frames>]
//   in.raw:  n x 4 int16 little endian (in0..in3)
//   out.raw: m x (4 int16 + 1 int32 stamp)
// tail_frames: extra zero frames after the input (reverb / delay tails).

#include "Vblock.h"
#include "verilated.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <vector>

static const size_t FIFO_DEPTH = 4;   // EurorackPmod fifo_depth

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
    long n_out = 0, overflow = 0, underrun = 0;
    bool started = false;
    std::deque<uint64_t> adc, dac;   // the codec's ADC / DAC FIFOs (EurorackPmod, depth 4)

    for (long k = 0; k < n_frames; k++) {
        // codec strobe: one ADC frame into the ADC FIFO (dropped when full)
        uint64_t frame = 0;
        if ((size_t)(4 * k) < in.size())
            for (int l = 0; l < 4; l++)
                frame |= (uint64_t)(uint16_t)in[4 * k + l] << (16 * l);
        if (adc.size() < FIFO_DEPTH) adc.push_back(frame); else overflow++;
        for (long c = 0; c < period; c++) {
            top->i_valid = !adc.empty();
            // an empty FIFO keeps presenting its last word (some stock cores,
            // e.g. DualWaveshaper, read the payload after the handshake)
            if (!adc.empty()) top->i_payload = adc.front();
            top->o_ready = dac.size() < FIFO_DEPTH;
            top->eval();
            const bool i_xfer = top->i_valid && top->i_ready;
            const bool o_xfer = top->o_valid && top->o_ready;
            const uint64_t o = top->o_payload;
            edge();
            if (i_xfer) adc.pop_front();
            if (o_xfer) dac.push_back(o);
        }
        // end of frame: the codec takes one frame from the DAC FIFO, stamped k
        if (!dac.empty()) {
            const uint64_t o = dac.front();
            dac.pop_front();
            started = true;
            int16_t rec[4];
            for (int l = 0; l < 4; l++) rec[l] = (int16_t)(o >> (16 * l));
            int32_t stamp = (int32_t)k;
            fwrite(rec, sizeof(int16_t), 4, fo);
            fwrite(&stamp, sizeof(int32_t), 1, fo);
            n_out++;
        } else if (started) {
            underrun++;
        }
    }
    fclose(fo);
    if (overflow)
        fprintf(stderr, "block_harness: WARNING %ld input frames dropped (ADC FIFO full)\n", overflow);
    if (underrun)
        fprintf(stderr, "block_harness: WARNING %ld output underruns (DAC FIFO empty)\n", underrun);
    printf("block_harness: %ld frames in, %ld out\n", n_frames, n_out);
    top->final();
    delete top;
    return 0;
}
