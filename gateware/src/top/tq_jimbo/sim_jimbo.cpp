// TQ-Jimbo full-SoC simulation harness (copy of tq_106/sim_juno.cpp; `pdm run tq-jimbo sim`, driven by sim_hw.py).
//
// Based on the upstream src/tb_cpp/sim_soc.cpp (left unchanged), plus:
//
//  - TRS MIDI in: bit-bangs MIDI bytes (31250 baud, 8N1) into the `midi_rx` port,
//    which feeds the same SerialRx -> MidiDecodeSerial path as on hardware.
//  - Audio out: records the synth's output stream at the `audio_o` tap (exact
//    samples handed to the codec, out2 / out3) into a 16-bit stereo WAV.
//
// Environment (all optional; without them it behaves like sim_soc.cpp, 5 s):
//   JUNO_MIDI        text file, one event per line: `<ms> <byte> [<byte> ...]`
//                    (decimal or 0x hex). Times are relative to the start mark.
//   JUNO_AUDIO_OUT   WAV path for out2 / out3, recorded from the start mark.
//   JUNO_CV_OUT      optional WAV path for out0 / out1 (CV outputs: filter CV, LFO;
//                    raw codec samples, 4000 per volt), recorded the same way.
//   JUNO_DURATION_MS length of the recording / MIDI script after the start mark.
//   JUNO_START_DELAY_MS  start mark = firmware boot message + this delay (default 300).
//   JUNO_NO_VIDEO    if set: don't write BMP frames (faster, less disk).
//   TQ106_BANK       factory bank image (factory/make_bank.py) to preload into the
//                    simulated flash at 0xF00000 (bank.rs); without it: no bank.
//
// The start mark is the firmware's `Hello from TQ-Jimbo!` UART line plus the
// delay, so options are applied before the first MIDI byte, as on hardware.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>

#include "Vtiliqua_soc.h"
#include "verilated.h"

#include "psram.h"
#include "dvi.h"

struct MidiEvent {
    uint64_t t_ns;
    std::vector<uint8_t> bytes;
};

static std::vector<MidiEvent> load_midi(const char* path) {
    std::vector<MidiEvent> ev;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        double ms;
        if (!(ss >> ms)) continue;
        MidiEvent e;
        e.t_ns = (uint64_t)(ms * 1e6);
        std::string tok;
        while (ss >> tok) e.bytes.push_back((uint8_t)strtoul(tok.c_str(), nullptr, 0));
        ev.push_back(e);
    }
    return ev;
}

static void write_wav(const char* path, const std::vector<int16_t>& l,
                      const std::vector<int16_t>& r, uint32_t fs) {
    FILE* f = fopen(path, "wb");
    if (!f) { printf("sim_jimbo: cannot write %s\n", path); return; }
    uint32_t n = (uint32_t)l.size(), data = n * 4, riff = 36 + data, fmt_len = 16;
    uint16_t pcm = 1, ch = 2, bits = 16, align = 4;
    uint32_t rate = fs, bps = fs * 4;
    fwrite("RIFF", 1, 4, f); fwrite(&riff, 4, 1, f); fwrite("WAVE", 1, 4, f);
    fwrite("fmt ", 1, 4, f); fwrite(&fmt_len, 4, 1, f); fwrite(&pcm, 2, 1, f);
    fwrite(&ch, 2, 1, f); fwrite(&rate, 4, 1, f); fwrite(&bps, 4, 1, f);
    fwrite(&align, 2, 1, f); fwrite(&bits, 2, 1, f);
    fwrite("data", 1, 4, f); fwrite(&data, 4, 1, f);
    for (uint32_t i = 0; i < n; i++) { fwrite(&l[i], 2, 1, f); fwrite(&r[i], 2, 1, f); }
    fclose(f);
    printf("sim_jimbo: wrote %u samples to %s\n", n, path);
}

int main(int argc, char** argv) {
    VerilatedContext* contextp = new VerilatedContext;
    contextp->commandArgs(argc, argv);
    Vtiliqua_soc* top = new Vtiliqua_soc{contextp};

    const char* midi_path  = getenv("JUNO_MIDI");
    const char* audio_path = getenv("JUNO_AUDIO_OUT");
    const char* cv_path    = getenv("JUNO_CV_OUT");
    const char* dur_env    = getenv("JUNO_DURATION_MS");
    const char* delay_env  = getenv("JUNO_START_DELAY_MS");
    const bool  no_video   = getenv("JUNO_NO_VIDEO") != nullptr;
    const bool  scripted   = midi_path || audio_path;
    const uint64_t duration_ns    = (uint64_t)((dur_env ? atof(dur_env) : 2000.0) * 1e6);
    const uint64_t start_delay_ns = (uint64_t)((delay_env ? atof(delay_env) : 300.0) * 1e6);

    std::vector<MidiEvent> midi;
    if (midi_path) {
        midi = load_midi(midi_path);
        printf("sim_jimbo: %zu MIDI events from %s\n", midi.size(), midi_path);
    }

    // ps; extended once the start mark is known. SIM_TIME_MS: sim_ui (13 menu pages)
    const char *sim_ms_env = getenv("SIM_TIME_MS");
    uint64_t sim_time = (uint64_t)((sim_ms_env ? atof(sim_ms_env) : 5000.0) * 1e9);
    if (scripted) sim_time = 60000e9;   // boot timeout

    // Exact clock edges in ps (the upstream harness steps whole ns and rounds each
    // half period down: 12.288 MHz audio ran at 12.5 MHz, +1.7 %, which skews the
    // sample rate against MIDI / wall-clock time). Each clock edge k is at
    // round(k * half_period); the loop jumps from edge to edge.
    const double half_sync_ps  = 1e12 / (2.0 * SYNC_CLK_HZ);
    const double half_dvi_ps   = 1e12 / (2.0 * DVI_CLK_HZ);
    const double half_audio_ps = 1e12 / (2.0 * AUDIO_CLK_HZ);
    printf("sync %i Hz, pixel %i Hz, audio %i Hz (exact edges)\n",
           SYNC_CLK_HZ, DVI_CLK_HZ, AUDIO_CLK_HZ);

    top->midi_rx = 1;   // serial idle
    top->i2s_sdout1 = 0;   // codec ADC data: silent inputs (no jacks patched)
    contextp->timeInc(1);
    top->rst_sync = 1;
    top->rst_dvi  = 1;
    top->rst_audio = 1;
    top->eval();

    contextp->timeInc(1);
    top->rst_sync = 0;
    top->rst_dvi = 0;
    top->rst_audio = 0;
    top->eval();

    uint32_t spiflash_size_bytes = 1024*1024*32;
    char *spiflash_data = (char*)malloc(spiflash_size_bytes);
    memset(spiflash_data, 0, spiflash_size_bytes);

#ifdef SPIFLASH_FW_OFFSET
    std::ifstream fin(FIRMWARE_BIN_PATH, std::ios::in | std::ios::binary);
    fin.read(spiflash_data + SPIFLASH_FW_OFFSET, spiflash_size_bytes);
#endif

    if (const char* bank_path = getenv("TQ106_BANK")) {
        std::ifstream fbank(bank_path, std::ios::in | std::ios::binary);
        fbank.read(spiflash_data + 0xF00000, 0x10000);
        printf("sim_jimbo: factory bank %s (%ld bytes) at 0xF00000\n", bank_path, (long)fbank.gcount());
    }

    PSRAMDriver psram_driver(top);
    DVIDriver dvi_driver(top);

#ifdef PSRAM_FW_OFFSET
    std::ifstream fin(FIRMWARE_BIN_PATH, std::ios::in | std::ios::binary);
    fin.read((char*)psram_driver.psram_data + PSRAM_FW_OFFSET, psram_driver.psram_size_bytes);
#endif

#ifdef BOOTINFO_BIN_PATH
    std::ifstream bootinfo_fin(BOOTINFO_BIN_PATH, std::ios::in | std::ios::binary);
    if (bootinfo_fin) {
        bootinfo_fin.read((char*)psram_driver.psram_data + BOOTINFO_OFFSET, 1024);
        printf("Loaded bootinfo to PSRAM offset 0x%x\n", BOOTINFO_OFFSET);
    } else {
        printf("Warning: Could not load bootinfo from %s\n", BOOTINFO_BIN_PATH);
    }
#endif

    // start mark, MIDI serializer and recorder state
    std::string uart_line;
    bool started = false;
    uint64_t t_start_ns = 0;
    const uint32_t bit_cycles = SYNC_CLK_HZ / 31250;    // 1920 at 60 MHz
    size_t ev_idx = 0, byte_idx = 0;
    bool tx_busy = false;
    uint16_t tx_frame = 0;      // start + 8 data + stop, LSB first
    int tx_bit = 0;
    uint32_t tx_cycles = 0;
    std::vector<int16_t> rec_l, rec_r, rec_cv0, rec_cv1;

    const uint64_t t0_ps = contextp->time();
    uint64_t k_sync = 1, k_dvi = 1, k_audio = 1;
    auto edge = [&](uint64_t k, double half) { return t0_ps + (uint64_t)llround(k * half); };

    while (contextp->time() < sim_time && !contextp->gotFinish()) {

        const uint64_t e_sync = edge(k_sync, half_sync_ps);
        const uint64_t e_dvi = edge(k_dvi, half_dvi_ps);
        const uint64_t e_audio = edge(k_audio, half_audio_ps);
        const uint64_t next = std::min(e_sync, std::min(e_dvi, e_audio));
        contextp->timeInc(next - contextp->time());
        const uint64_t timestamp_ns = next / 1000;

        top->spiflash_data = ((uint32_t*)spiflash_data)[top->spiflash_addr];

        if (next == e_dvi) {
            k_dvi++;
            top->clk_dvi = !top->clk_dvi;
            if (!no_video) dvi_driver.post_edge();
        }

        if (next == e_sync) {
            k_sync++;
            top->clk_sync = !top->clk_sync;
            psram_driver.post_edge();
            top->eval();
            if (top->clk_sync) {
                if (top->uart0_w_stb) {
                    char c = (char)top->uart0_w_data;
                    putchar(c);
                    if (c == '\n') {
                        if (!started && scripted &&
                            uart_line.find("Hello from TQ-Jimbo") != std::string::npos) {
                            started = true;
                            t_start_ns = timestamp_ns + start_delay_ns;
                            sim_time = (t_start_ns + duration_ns) * 1000;
                            printf("sim_jimbo: start mark at %.3f s\n", t_start_ns / 1e9);
                        }
                        uart_line.clear();
                    } else {
                        uart_line.push_back(c);
                    }
                }

                // MIDI serializer (one bit per bit_cycles sync cycles)
                if (tx_busy) {
                    if (++tx_cycles >= bit_cycles) {
                        tx_cycles = 0;
                        if (++tx_bit >= 10) {
                            tx_busy = false;
                        } else {
                            top->midi_rx = (tx_frame >> tx_bit) & 1;
                        }
                    }
                }
                if (!tx_busy && started && ev_idx < midi.size() &&
                    timestamp_ns >= t_start_ns + midi[ev_idx].t_ns) {
                    uint8_t b = midi[ev_idx].bytes[byte_idx];
                    tx_frame = (uint16_t)((b << 1) | (1 << 9));   // start 0, data, stop 1
                    tx_bit = 0; tx_cycles = 0; tx_busy = true;
                    top->midi_rx = 0;
                    if (++byte_idx >= midi[ev_idx].bytes.size()) { byte_idx = 0; ev_idx++; }
                }

                // recorder: out2 / out3 at the synth output tap
                if (started && timestamp_ns >= t_start_ns && top->audio_stb) {
                    uint64_t a = top->audio_o;
                    rec_l.push_back((int16_t)((a >> 32) & 0xFFFF));
                    rec_r.push_back((int16_t)((a >> 48) & 0xFFFF));
                    if (cv_path) {
                        rec_cv0.push_back((int16_t)(a & 0xFFFF));
                        rec_cv1.push_back((int16_t)((a >> 16) & 0xFFFF));
                    }
                }
            }
        }

        if (next == e_audio) {
            k_audio++;
            top->clk_audio = !top->clk_audio;
        }

        top->eval();
    }

    if (scripted && !started) {
        printf("sim_jimbo: ERROR no boot message before timeout\n");
        return 1;
    }
    if (ev_idx < midi.size()) {
        printf("sim_jimbo: WARNING %zu MIDI events not sent (duration too short)\n",
               midi.size() - ev_idx);
    }
    if (audio_path) write_wav(audio_path, rec_l, rec_r, 48000);
    if (cv_path) write_wav(cv_path, rec_cv0, rec_cv1, 48000);
    return 0;
}
