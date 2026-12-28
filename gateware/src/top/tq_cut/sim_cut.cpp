// TQ-CUT full-SoC simulation harness (`pdm run tq-cut sim`, driven by sim_hw.py).
//
// Based on the upstream src/tb_cpp/sim_soc.cpp (left unchanged), plus:
//
//  - TRS MIDI in: bit-bangs MIDI bytes (31250 baud, 8N1) into the `midi_rx` port,
//    which feeds the same SerialRx -> MidiDecodeSerial path as on hardware.
//  - Audio in: the core's input frame comes from the `audio_in` port (the codec
//    ADC is bypassed; the codec's own frame strobe `adc_stb` still sets the
//    rate): a WAV on in0 (or in0..in3, one file channel per jack) plus constant
//    CV volts on the other jacks.
//  - Audio out: records the core's output stream at the `audio_o` tap (exact
//    samples handed to the codec, out0..out3) into a 16-bit 4-channel WAV
//    (out3 = main out).
//  - Codec FIFO model and stall counters (`codec_frm` tap = the codec's frame
//    event in the audio domain, where the real ADC FIFO is written and the DAC
//    FIFO read; EurorackPmod, depth 4). The harness keeps its own copy of both
//    FIFOs, as block_harness.cpp does:
//      ADC: each codec frame pushes the next input frame index (dropped when
//        the model holds 4 = the core fell behind); the core's input payload is
//        the frame at the model's head, popped when the core takes it.
//      DAC: each core output is pushed; each codec frame pops one and records
//        it. Empty = underrun: the codec repeats its last sample, recorded as
//        a repeat (as on hardware).
//    So a stall changes the WAV the way it would on the module, and is
//    reported: dropped input frames, DAC underruns, the longest wait of an
//    input frame in the ADC FIFO and the smallest margin between an output
//    and the codec frame that takes it. The model ignores the AsyncFIFO
//    pointer synchronisers (a few clock cycles), so margins < ~0.3 us are
//    marginal on hardware too.
//
// Alignment: input frame 0 is the first codec frame after the start mark;
// output recording starts with the first output after input frame 0 was
// taken. A block without added delay therefore gives out[k] for in[k].
//
// Environment (all optional; without them it behaves like sim_soc.cpp, 5 s):
//   CUT_MIDI        text file, one event per line: `<ms> <byte> [<byte> ...]`
//                    (decimal or 0x hex). Times are relative to the start mark.
//   CUT_AUDIO_OUT   WAV path for out0..out3 (4 channels), recorded from the start mark.
//   CUT_AUDIO_IN    48 kHz 16-bit WAV played into in0 (file channel c -> in<c>),
//                  from the start mark; silence after its end.
//   CUT_CV          constant CV per jack in volts, e.g. `in1=2.5,in3=-1`
//                  (jacks the WAV doesn't cover; also before the start mark).
//   CUT_DURATION_MS length of the recording / MIDI script after the start mark.
//   CUT_START_DELAY_MS  start mark = firmware boot message + this delay (default 300).
//   CUT_NO_VIDEO    if set: don't write BMP frames (faster, less disk).
//   CUT_TRACE_US    if set: print every frame whose core time is above this (us).
//
// The start mark is the firmware's `Hello from TQ-CUT!` UART line plus the
// delay, so options are applied before the first MIDI byte, as on hardware.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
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
    // sent in time order (stable: same-time events keep their file order)
    std::stable_sort(ev.begin(), ev.end(),
                     [](const MidiEvent& a, const MidiEvent& b) { return a.t_ns < b.t_ns; });
    return ev;
}

// 4-channel 16-bit WAV; `frames` interleaved out0..out3
static void write_wav(const char* path, const std::vector<int16_t>& frames, uint32_t fs) {
    FILE* f = fopen(path, "wb");
    if (!f) { printf("sim_cut: cannot write %s\n", path); return; }
    const uint16_t ch = 4;
    uint32_t n = (uint32_t)(frames.size() / ch), data = n * 2 * ch, riff = 36 + data, fmt_len = 16;
    uint16_t pcm = 1, bits = 16, align = 2 * ch;
    uint32_t rate = fs, bps = fs * align;
    fwrite("RIFF", 1, 4, f); fwrite(&riff, 4, 1, f); fwrite("WAVE", 1, 4, f);
    fwrite("fmt ", 1, 4, f); fwrite(&fmt_len, 4, 1, f); fwrite(&pcm, 2, 1, f);
    fwrite(&ch, 2, 1, f); fwrite(&rate, 4, 1, f); fwrite(&bps, 4, 1, f);
    fwrite(&align, 2, 1, f); fwrite(&bits, 2, 1, f);
    fwrite("data", 1, 4, f); fwrite(&data, 4, 1, f);
    fwrite(frames.data(), 2, frames.size(), f);
    fclose(f);
    printf("sim_cut: wrote %u samples to %s\n", n, path);
}

// 16-bit PCM WAV -> frames of 4 lanes (file channel c -> lane c). Empty on error.
static std::vector<int16_t> read_wav(const char* path, uint32_t* fs_out) {
    std::vector<int16_t> out;
    std::ifstream f(path, std::ios::binary);
    if (!f) { printf("sim_cut: cannot read %s\n", path); return out; }
    char id[4]; uint32_t sz;
    f.read(id, 4); f.read((char*)&sz, 4); f.read(id, 4);
    uint16_t ch = 0, bits = 0; uint32_t fs = 0;
    while (f.read(id, 4) && f.read((char*)&sz, 4)) {
        if (!memcmp(id, "fmt ", 4)) {
            std::vector<char> b(sz); f.read(b.data(), sz);
            memcpy(&ch, &b[2], 2); memcpy(&fs, &b[4], 4); memcpy(&bits, &b[14], 2);
        } else if (!memcmp(id, "data", 4)) {
            if (bits != 16 || ch == 0) { printf("sim_cut: %s: 16-bit PCM expected\n", path); return out; }
            std::vector<int16_t> raw(sz / 2); f.read((char*)raw.data(), sz);
            size_t n = raw.size() / ch;
            out.assign(n * 4, 0);
            for (size_t i = 0; i < n; i++)
                for (int c = 0; c < ch && c < 4; c++) out[4 * i + c] = raw[ch * i + c];
            *fs_out = fs;
            return out;
        } else {
            f.seekg(sz + (sz & 1), std::ios::cur);
        }
    }
    printf("sim_cut: %s: no data chunk\n", path);
    return out;
}

// "in1=2.5,in3=-1" -> raw ASQ per lane (+-8.192 V full scale)
static void parse_cv(const char* s, int16_t cv[4], bool set[4]) {
    std::string str(s);
    std::stringstream ss(str);
    std::string item;
    while (std::getline(ss, item, ',')) {
        size_t eq = item.find('=');
        if (eq == std::string::npos || item.compare(0, 2, "in") != 0) continue;
        int lane = atoi(item.substr(2, eq - 2).c_str());
        double v = atof(item.substr(eq + 1).c_str());
        if (lane < 0 || lane > 3) continue;
        long raw = lround(v / 8.192 * 32768.0);
        cv[lane] = (int16_t)std::max(-32768L, std::min(32767L, raw));
        set[lane] = true;
    }
}

int main(int argc, char** argv) {
    VerilatedContext* contextp = new VerilatedContext;
    contextp->commandArgs(argc, argv);
    Vtiliqua_soc* top = new Vtiliqua_soc{contextp};

    const char* midi_path  = getenv("CUT_MIDI");
    const char* audio_path = getenv("CUT_AUDIO_OUT");
    const char* dur_env    = getenv("CUT_DURATION_MS");
    const char* delay_env  = getenv("CUT_START_DELAY_MS");
    const bool  no_video   = getenv("CUT_NO_VIDEO") != nullptr;
    const char* audio_in_path = getenv("CUT_AUDIO_IN");
    const char* cv_env     = getenv("CUT_CV");
    const bool  scripted   = midi_path || audio_path || audio_in_path;
    const uint64_t duration_ns    = (uint64_t)((dur_env ? atof(dur_env) : 2000.0) * 1e6);
    const uint64_t start_delay_ns = (uint64_t)((delay_env ? atof(delay_env) : 300.0) * 1e6);

    std::vector<MidiEvent> midi;
    if (midi_path) {
        midi = load_midi(midi_path);
        printf("sim_cut: %zu MIDI events from %s\n", midi.size(), midi_path);
    }

    std::vector<int16_t> audio_in;   // frames x 4 lanes
    uint32_t audio_in_fs = 0;
    if (audio_in_path) {
        audio_in = read_wav(audio_in_path, &audio_in_fs);
        if (audio_in.empty()) return 1;
        if (audio_in_fs != 48000) {
            printf("sim_cut: %s is %u Hz, 48000 expected\n", audio_in_path, audio_in_fs);
            return 1;
        }
        printf("sim_cut: %zu input frames from %s\n", audio_in.size() / 4, audio_in_path);
    }
    int16_t cv[4] = {0, 0, 0, 0};
    bool cv_set[4] = {false, false, false, false};
    if (cv_env) parse_cv(cv_env, cv, cv_set);
    // input frame k (k < 0: before the start mark, CV only)
    auto in_frame = [&](long k) -> uint64_t {
        uint64_t v = 0;
        for (int l = 0; l < 4; l++) {
            int16_t s = cv_set[l] ? cv[l] : 0;
            if (k >= 0 && (size_t)(4 * k + l) < audio_in.size() && !cv_set[l]) s = audio_in[4 * k + l];
            v |= (uint64_t)(uint16_t)s << (16 * l);
        }
        return v;
    };

    uint64_t sim_time = 5000e9;     // ps; extended once the start mark is known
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
    top->audio_in = in_frame(-1);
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
    std::vector<int16_t> rec;       // out0..out3 interleaved
    bool rec_on = false;            // input frame 0 taken: outputs from here are recorded

    // codec FIFO models (see header)
    static const size_t FIFO_DEPTH = 4;
    struct InEntry { long idx; uint64_t t_ps; };            // input frame, codec write time
    struct OutEntry { uint64_t frame; uint64_t t_ps; bool rec; };
    std::deque<InEntry> adc_q;
    std::deque<OutEntry> dac_q;
    long next_in = -1;              // index pushed by the next codec frame (-1: before start)
    bool prev_adc = false, prev_out = false;
    uint64_t prev_out_frame = 0;
    uint64_t last_out = 0;          // the codec's held DAC frame
    bool rec_started = false;       // first recorded frame popped by the codec
    // stall counters (from the start mark on)
    long n_codec = 0, n_taken = 0, adc_drops = 0, dac_underruns = 0, desync = 0, dac_full = 0;
    long first_drop = -1, first_underrun = -1;
    double max_wait_us = 0, min_slack_us = 1e9;
    // core processing time: input frame taken -> its output frame (FIFO order)
    std::deque<uint64_t> take_t;
    double max_proc_us = 0;
    long n_proc = 0, n_proc_late = 0, max_dac_level = 0;
    std::vector<long> late_frames;  // first few outputs that left after the next input was taken
    std::vector<float> proc_us;     // every frame's core time (percentiles)
    const double trace_us = getenv("CUT_TRACE_US") ? atof(getenv("CUT_TRACE_US")) : 0;
    // PSRAM bus taps (sync cycles while recording): shared bus busy, capture
    // bus busy, capture transactions (cyc high .. low): wait to the first ack
    // and length, reads and writes apart
    long cyc_total = 0, cyc_all_busy = 0, cyc_cut_busy = 0;
    bool cut_cyc_prev = false, cut_acked = false, cut_we = false;
    long cut_t0 = 0;
    std::vector<int> cut_wait[2], cut_len[2];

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
                            uart_line.find("Hello from TQ-CUT") != std::string::npos) {
                            started = true;
                            t_start_ns = timestamp_ns + start_delay_ns;
                            sim_time = (t_start_ns + duration_ns) * 1000;
                            printf("sim_cut: start mark at %.3f s\n", t_start_ns / 1e9);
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

                if (started && next_in < 0 && timestamp_ns >= t_start_ns) next_in = 0;

                // strobes seen high at the previous edge = transferred on this one.
                // Output first: an output transferred on the same edge as input
                // frame 0 belongs to an earlier frame.
                if (prev_out) {
                    if (dac_q.size() >= FIFO_DEPTH) {
                        if (rec_on) dac_full++;     // can't happen: o.ready = not full
                    } else {
                        dac_q.push_back({prev_out_frame, next, rec_on});
                        if (rec_on && !take_t.empty()) {
                            const double us = (next - take_t.front()) / 1e6;
                            take_t.pop_front();
                            max_proc_us = std::max(max_proc_us, us);
                            proc_us.push_back((float)us);
                            if (trace_us > 0 && us > trace_us)
                                printf("sim_cut: slow frame %ld %.2f us at %.3f ms\n", n_proc, us,
                                       (next / 1000 - t_start_ns) / 1e6);
                            // the next input frame was already taken
                            if (!take_t.empty()) {
                                if (late_frames.size() < 8) late_frames.push_back(n_proc);
                                n_proc_late++;
                            }
                            n_proc++;
                        }
                    }
                }
                if (prev_adc) {
                    if (adc_q.empty()) {
                        if (next_in > 0) desync++;
                    } else {
                        const InEntry e = adc_q.front();
                        adc_q.pop_front();
                        if (e.idx >= 0) {
                            n_taken++;
                            max_wait_us = std::max(max_wait_us, (next - e.t_ps) / 1e6);
                            if (e.idx == 0) rec_on = true;
                            if (rec_on) take_t.push_back(next);
                        }
                    }
                }
                // PSRAM bus taps (bit 0 cyc, 1 stb, 2 ack, 3 we)
                if (rec_on) {
                    const unsigned bc = top->bus_cut, ba = top->bus_all;
                    cyc_total++;
                    if (ba & 1) cyc_all_busy++;
                    const bool cyc = bc & 1;
                    if (cyc) cyc_cut_busy++;
                    if (cyc && !cut_cyc_prev) { cut_t0 = cyc_total; cut_acked = false; cut_we = (bc >> 3) & 1; }
                    if (cyc && (bc & 4) && !cut_acked) {
                        cut_acked = true;
                        cut_wait[cut_we].push_back((int)(cyc_total - cut_t0));
                    }
                    if (!cyc && cut_cyc_prev) cut_len[cut_we].push_back((int)(cyc_total - cut_t0));
                    cut_cyc_prev = cyc;
                }
                // input payload: the model FIFO's head (an empty FIFO keeps the last)
                if (!adc_q.empty()) top->audio_in = in_frame(adc_q.front().idx);
                prev_adc = top->adc_stb;
                prev_out = top->audio_stb;
                prev_out_frame = top->audio_o;
            }
        }

        if (next == e_audio) {
            k_audio++;
            // codec frame event: codec_frm high in the audio cycle ending at this
            // rising edge (DAC FIFO read now, ADC FIFO write one cycle later)
            if (!top->clk_audio && top->codec_frm) {
                const bool counting = next_in >= 0;
                // DAC side: the codec takes one output frame
                if (rec_started) max_dac_level = std::max(max_dac_level, (long)dac_q.size());
                if (!dac_q.empty()) {
                    const OutEntry o = dac_q.front();
                    dac_q.pop_front();
                    last_out = o.frame;
                    if (o.rec) {
                        rec_started = true;
                        min_slack_us = std::min(min_slack_us, (next - o.t_ps) / 1e6);
                    }
                    if (o.rec || rec_started)
                        for (int l = 0; l < 4; l++) rec.push_back((int16_t)((last_out >> (16 * l)) & 0xFFFF));
                } else if (rec_started) {
                    dac_underruns++;
                    if (first_underrun < 0) first_underrun = (long)(rec.size() / 4);
                    for (int l = 0; l < 4; l++) rec.push_back((int16_t)((last_out >> (16 * l)) & 0xFFFF));
                }
                // ADC side: next input frame into the FIFO (dropped when full)
                if (counting) n_codec++;
                if (adc_q.size() < FIFO_DEPTH) {
                    adc_q.push_back({next_in, next});
                    if (adc_q.size() == 1) top->audio_in = in_frame(next_in);
                } else if (counting) {
                    adc_drops++;
                    if (first_drop < 0) first_drop = next_in;
                }
                if (counting) next_in++;
            }
            top->clk_audio = !top->clk_audio;
        }

        top->eval();
    }

    if (scripted && !started) {
        printf("sim_cut: ERROR no boot message before timeout\n");
        return 1;
    }
    if (ev_idx < midi.size()) {
        printf("sim_cut: WARNING %zu MIDI events not sent (duration too short)\n",
               midi.size() - ev_idx);
    }
    if (scripted) {
        printf("sim_cut: codec frames %ld, input frames taken %ld, max input wait %.2f us, "
               "min margin to the codec DAC read %.2f us (incl. FIFO backlog; frame %.2f us)\n",
               n_codec, n_taken, max_wait_us, rec_started ? min_slack_us : 0.0, 1e6 / 48000.0);
        printf("sim_cut: core time per frame (input taken -> output) max %.2f us; "
               "%ld of %ld outputs left after the next input was taken; max DAC FIFO level %ld\n",
               max_proc_us, n_proc_late, n_proc, max_dac_level);
        if (n_proc_late) {
            printf("sim_cut: late outputs (first):");
            for (long f : late_frames) printf(" %ld", f);
            printf("\n");
        }
        if (!proc_us.empty()) {
            std::vector<float> v = proc_us;
            std::sort(v.begin(), v.end());
            auto pct = [&](double q) { return v[std::min(v.size() - 1, (size_t)(q * v.size()))]; };
            double sum = 0; for (float f : v) sum += f;
            printf("sim_cut: core time us: mean %.2f, p50 %.2f, p90 %.2f, p99 %.2f, p99.9 %.2f, max %.2f\n",
                   sum / v.size(), pct(0.5), pct(0.9), pct(0.99), pct(0.999), v.back());
        }
        if (cyc_total) {
            printf("sim_cut: PSRAM bus busy %.1f %% (capture %.1f %%) over %ld cycles\n",
                   100.0 * cyc_all_busy / cyc_total, 100.0 * cyc_cut_busy / cyc_total, cyc_total);
            for (int w = 0; w < 2; w++) {
                std::vector<int> a = cut_wait[w], b = cut_len[w];
                if (a.empty()) continue;
                std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
                double sa = 0, sb = 0; for (int x : a) sa += x; for (int x : b) sb += x;
                printf("sim_cut: capture %s bursts %zu (%.2f per frame): wait to 1st ack cycles mean %.1f p99 %d max %d; "
                       "length mean %.1f p99 %d max %d\n", w ? "write" : "read", a.size(),
                       (double)a.size() / std::max<long>(1, n_proc), sa / a.size(), a[a.size() * 99 / 100], a.back(),
                       sb / b.size(), b.empty() ? 0 : b[b.size() * 99 / 100], b.empty() ? 0 : b.back());
            }
        }
        if (adc_drops)
            printf("sim_cut: WARNING %ld input frames dropped (ADC FIFO full), first: input frame %ld\n",
                   adc_drops, first_drop);
        if (dac_underruns)
            printf("sim_cut: WARNING %ld output underruns (DAC FIFO empty, sample repeated), first at output %ld\n",
                   dac_underruns, first_underrun);
        if (desync || dac_full)
            printf("sim_cut: WARNING FIFO model out of step with the gateware "
                   "(%ld takes from an empty ADC model, %ld pushes into a full DAC model)\n",
                   desync, dac_full);
        if (!adc_drops && !dac_underruns && !desync && !dac_full)
            printf("sim_cut: no stalls\n");
    }
    if (audio_path) write_wav(audio_path, rec, 48000);
    return 0;
}
