#![no_std]
#![no_main]

use critical_section::Mutex;
use log::{info, error};
use riscv_rt::entry;
use irq::handler;
use core::cell::RefCell;
use embassy_sync::blocking_mutex::{Mutex as FlashMutex, raw::NoopRawMutex};

use midi_types::*;
use midi_convert::parse::MidiTryParseSlice;

use tiliqua_pac as pac;
use tiliqua_hal as hal;
use tiliqua_lib::*;
use tiliqua_lib::draw;
use pac::constants::*;
use tiliqua_hal::persist::Persist;
use tiliqua_fw::*;
use tiliqua_fw::options::*;
use opts::{Options, OptionTrait};

use tiliqua_hal::embedded_graphics::prelude::*;

use opts::persistence::*;
use hal::pca9635::Pca9635Driver;
use hal::tusb322::TUSB322Driver;
use hal::i2c::{I2cBus, I2cDevice};
use static_cell::StaticCell;

use embassy_embedded_hal::flash::partition::BlockingPartition;

pub const TICK_PERIOD_MS: u32 = 5;
/// core time report on the serial log (`core: …`): one per window while a
/// key acts or when the boot max rises, else one per CORE_TIME_IDLE_MS
const CORE_TIME_WINDOW_MS: u32 = 1_000;
const CORE_TIME_IDLE_MS: u32 = 60_000;

// Fixed menu appearance.
const HUE: u8 = 10;
const PERSIST: u8 = 15;
const PERSIST_HELP: u8 = 64;
/// Keep the menu on screen this long after the last encoder touch (the shared
/// UI library hides it after 1 s).
const MENU_SHOW_MS: u32 = 4000;

/// Simulation only (`--features sim_pages`, used by `sim_ui.py`): the Verilator
/// SoC harness has no encoder, so step to the next menu page every
/// `SIM_PAGE_TICKS` and log it, one screenshot per page. Returns true on a change.
#[cfg(feature = "sim_pages")]
static DRAWS: portable_atomic::AtomicU32 = portable_atomic::AtomicU32::new(0);

#[cfg(feature = "sim_pages")]
fn sim_step_pages(opts: &mut Opts) -> bool {
    use portable_atomic::{AtomicU32, Ordering};
    const SIM_PAGE_TICKS: u32 = 54; // 270 ms per page
    static TICKS: AtomicU32 = AtomicU32::new(0);
    let t = TICKS.fetch_add(1, Ordering::Relaxed) + 1;
    if t % SIM_PAGE_TICKS != 0 {
        return false;
    }
    let before = opts.page().value();
    opts.page_mut().tick_up();
    let after = opts.page().value();
    if after == before {
        return false;
    }
    info!("sim_pages: {} drawn {}x", before.as_str(), DRAWS.swap(0, Ordering::Relaxed));
    info!("sim_pages: page {}", after.as_str());
    true
}

fn tick_handler(app: &Mutex<RefCell<App>>) {
    #[cfg(feature = "stack_watch")]
    tiliqua_fw::stack_watch::isr_enter();
    tick_body(app);
    #[cfg(feature = "stack_watch")]
    tiliqua_fw::stack_watch::isr_exit();
}

#[inline(never)]
fn tick_body(app: &Mutex<RefCell<App>>) {

    critical_section::with(|cs| {

        let mut app = app.borrow_ref_mut(cs);
        // Plain &mut App: option reads borrow `app.ui.opts` while `app.cut` is
        // written (disjoint fields), no Opts copies on the shared stack.
        let app = &mut *app;

        app.ui.update();
        app.uptime_ms = app.uptime_ms.wrapping_add(TICK_PERIOD_MS);
        #[cfg(feature = "sim_pages")]
        if sim_step_pages(&mut app.ui.opts) {
            app.ui.external_modify();
        }
        let key = cc_map_key(&app.ui.opts);
        if key != app.cc_key {
            app.cc_key = key;
            app.cc_map = CcMap::build(&app.ui.opts);
        }
        let serial_debug = app.ui.opts.misc.serial_debug.value == UsbMidiSerialDebug::On;
        let cc_highlight = app.ui.opts.misc.cc_highlight.value == CcHighlight::On;

        //
        // MIDI traffic: forwarded to the core by the hardware; the SoC peeks a
        // copy for the CC map and the serial dump. Drain the whole read FIFO
        // (depth 8) each tick, so fast CC streams aren't dropped.
        //

        let mut last_cc_index = None;
        for _ in 0..8 {
            let midi_word = app.cut.midi_read();
            if midi_word == 0 {
                break;
            }
            app.ui.midi_activity();
            if matches!(MidiMessage::try_parse_slice(&[(midi_word & 0xFF) as u8, (midi_word >> 8) as u8, (midi_word >> 16) as u8]),
                        Ok(MidiMessage::NoteOn(_, _, v)) if u8::from(v) > 0) {
                app.played_ms = app.uptime_ms;     // a key keeps the menu on screen
            }

            let bytes = [
                (midi_word & 0xFF) as u8,
                ((midi_word >> 8) & 0xFF) as u8,
                ((midi_word >> 16) & 0xFF) as u8,
            ];
            if let Ok(MidiMessage::ControlChange(_, cc, val)) = MidiMessage::try_parse_slice(&bytes) {
                if let Some(idx) = app.cc_map.lookup(cc.into()) {
                    last_cc_index = Some(idx);
                    apply_cc(&mut app.ui.opts, idx, val.into());
                }
            }

            // Optional raw MIDI dump: queued here, printed by the main loop (no
            // log formatting on the ISR stack).
            if serial_debug {
                app.midi_log.push_back(midi_word).ok();
            }
        }

        if cc_highlight {
            if let Some(idx) = last_cc_index {
                app.ui.opts.select_global(idx);
                app.ui.external_modify();
            }
        }

        //
        // Core parameters (targets; the gateware smooths them)
        //

        // Acting keys, clock status (CUT page, key strip)
        let (keys, clock, ready) = app.cut.status();
        app.status.keys = keys;
        app.status.latched = app.cut.fx_latch();
        // an acting key keeps the menu on (the key strip / table)
        if keys != 0 {
            app.played_ms = app.uptime_ms;
        }
        let text = tiliqua_fw::keys::status_text(clock, ready, app.cut.beat());
        if text.as_str() != app.ui.opts.cut.status.value.as_str() {
            app.ui.opts.cut.status.value.clear();
            app.ui.opts.cut.status.value.push_str(&text).ok();
        }

        // core time: max per window, since boot (main loop logs it)
        let (t, over, late) = app.cut.core_time();
        app.core_win = app.core_win.max(t);
        app.core_all = app.core_all.max(t);
        app.core_keys |= keys != 0;
        if app.uptime_ms % CORE_TIME_WINDOW_MS == 0 {
            if app.core_keys || app.core_all > app.core_logged
                    || app.uptime_ms % CORE_TIME_IDLE_MS == 0 {
                app.core_log = Some(CoreTime { win: app.core_win, all: app.core_all, over, late,
                                               keys: app.core_keys });
                app.core_logged = app.core_all;
            }
            app.core_win = 0;
            app.core_keys = false;
        }

        let opts = &app.ui.opts;
        app.params.update(&mut app.cut, opts);
        app.cut.set_midi_channel_filter(opts.midi.channel.value.to_filter());
    });
}

fn global_index(opts: &Opts, opt: &dyn OptionTrait) -> usize {
    let key = opt.key().value();
    opts.all().enumerate()
        .find(|(_, o)| o.key().value() == key)
        .expect("cc_map: option key not found").0
}

/// Absolute CC -> option (the CC range 0..127 spans the option's range).
fn apply_cc(opts: &mut Opts, global_index: usize, value: u8) {
    if let Some(opt) = opts.all_mut().nth(global_index) {
        opt.set_from_cc(value);
    }
}

/// CC map from the CC-MAP page: per slot (CC number, global option index);
/// CC 0 = slot off. Small on purpose (8 entries instead of upstream's 128-entry
/// `MidiCcMapper`, which also had to be rebuilt on the shared stack).
#[derive(Clone, Copy)]
struct CcMap([(u8, u16); 8]);

impl CcMap {
    #[inline(never)]
    fn build(opts: &Opts) -> Self {
        let mut m = [(0u8, 0u16); 8];
        for (i, (cc, target)) in opts.cc_map.slots().into_iter().enumerate() {
            if let (true, Some(opt)) = (cc != 0, opts.cc_target(target)) {
                m[i] = (cc, global_index(opts, opt) as u16);
            }
        }
        CcMap(m)
    }

    /// Option index for `cc` (a later slot wins).
    fn lookup(&self, cc: u8) -> Option<usize> {
        self.0.iter().rev().find(|e| e.0 == cc && cc != 0).map(|e| e.1 as usize)
    }
}

/// Key of the CC-MAP page values (rebuild the mapper when it changes).
fn cc_map_key(opts: &Opts) -> u64 {
    opts.cc_map.slots().iter().fold(0u64, |k, &(cc, t)| {
        k.wrapping_mul(0x100000001b3).wrapping_add(((cc as u64) << 8) | t as u64)
    })
}

static I2C0_BUS: StaticCell<I2cBus<I2c0>> = StaticCell::new();

type Ui = ui::UI<Encoder0, EurorackPmod0, I2cDevice<'static, I2c0>, Opts>;

struct App {
    ui: Ui,
    cut: Cut,
    params: tiliqua_fw::params::ParamWriter,
    status: tiliqua_fw::keys::Status,
    // last MIDI note-on or acting key (uptime ms): keeps the menu shown
    played_ms: u32,
    cc_map: CcMap,
    cc_key: u64,
    uptime_ms: u32,
    // raw MIDI words for the `serial-debug` dump, printed by the main loop
    midi_log: heapless::Deque<u32, 16>,
    // core time (60 MHz cycles): this window's max, since boot; the report
    core_win: u16,
    core_all: u16,
    core_log: Option<CoreTime>,
    core_logged: u16,
    core_keys: bool,
}

#[derive(Clone, Copy)]
struct CoreTime {
    win: u16,
    all: u16,
    over: u16,
    late: u16,
    keys: bool,
}

/// 60 MHz cycles -> (µs, tenths)
fn cycles_us(c: u16) -> (u32, u32) {
    let t = (c as u32 * 10 + 30) / 60;
    (t / 10, t % 10)
}

impl App {
    pub fn new(ui: Ui, cut: Cut) -> Self {
        let cc_map = CcMap::build(&ui.opts);
        let cc_key = cc_map_key(&ui.opts);
        Self {
            ui,
            cut,
            params: tiliqua_fw::params::ParamWriter::new(),
            status: Default::default(),
            played_ms: 0,
            cc_map,
            cc_key,
            uptime_ms: 0,
            midi_log: heapless::Deque::new(),
            core_win: 0,
            core_all: 0,
            core_log: None,
            core_logged: 0,
            core_keys: false,
        }
    }
}

type FlashT = SPIFlash0;
type FlashPart = BlockingPartition<'static, NoopRawMutex, FlashT>;

// Long-lived objects live in statics instead of `main`'s stack frame (block RAM
// holds data and the one stack shared by the main loop and the tick ISR; see
// TQ-106 for the measurements). Each is created by its own `#[inline(never)]`
// step, so only one step's temporaries are on the stack at a time.

static FLASH: StaticCell<FlashMutex<NoopRawMutex, RefCell<FlashT>>> = StaticCell::new();
/// main loop's snapshot of the options (drawing, saving), see `copy_opts`
static VIEW: StaticCell<Opts> = StaticCell::new();
static FLASH_PERSIST: StaticCell<Option<FlashOptionsPersistence<FlashPart>>> = StaticCell::new();
static APP: StaticCell<Mutex<RefCell<App>>> = StaticCell::new();
/// Parsed bootinfo (manifest: name, tag, help texts, option window).
static BOOTINFO: StaticCell<bootinfo::BootInfo> = StaticCell::new();

/// `*dst = src.clone()` in its own frame.
#[inline(never)]
fn copy_opts(dst: &mut Opts, src: &Opts) {
    dst.clone_from(src);
}

#[inline(never)]
fn init_bootinfo() -> &'static bootinfo::BootInfo {
    BOOTINFO.init(unsafe { bootinfo::BootInfo::from_addr(BOOTINFO_BASE) }.expect("invalid bootinfo"))
}

#[inline(never)]
fn init_view() -> &'static mut Opts {
    VIEW.init(Opts::default())
}

#[inline(never)]
fn init_flash_persist(flash: &'static FlashMutex<NoopRawMutex, RefCell<FlashT>>,
                      window: Option<core::ops::Range<u32>>, opts: &mut Opts)
                      -> &'static mut Option<FlashOptionsPersistence<FlashPart>> {
    FLASH_PERSIST.init(FlashOptionsPersistence::open_partition(flash, window, opts))
}

#[inline(never)]
fn init_app(opts: &Opts, make_ui: impl FnOnce(Opts) -> Ui, cut: Cut)
            -> &'static Mutex<RefCell<App>> {
    APP.init(Mutex::new(RefCell::new(App::new(make_ui(opts.clone()), cut))))
}

#[entry]
fn main() -> ! {
    #[cfg(feature = "stack_watch")]
    tiliqua_fw::stack_watch::paint();
    let peripherals = pac::Peripherals::take().expect("unable to take peripherals");
    let serial = Serial0::new(peripherals.UART0);
    let mut persist = Persist0::new(peripherals.PERSIST_PERIPH);
    let spiflash = SPIFlash0::new(
        peripherals.SPIFLASH_CTRL,
        SPIFLASH_BASE,
        SPIFLASH_SZ_BYTES
    );
    crate::handlers::logger_init(serial);

    // sim_cut.cpp waits for this line (start mark)
    info!("Hello from TQ-CUT!");

    let bootinfo = init_bootinfo();
    let modeline = bootinfo.modeline.clone().maybe_override_fixed(
        FIXED_MODELINE, CLOCK_DVI_HZ);
    let mut display = hal::new_framebuffer!(peripherals, modeline.clone());

    let mut i2c1 = I2c1::new(peripherals.I2C1);
    let mut pmod = EurorackPmod0::new(peripherals.PMOD0_PERIPH);
    calibration::CalibrationConstants::load_or_default(&mut i2c1, &mut pmod);

    let (flash, window) = (FLASH.init(FlashMutex::new(RefCell::new(spiflash))),
                           bootinfo.manifest.get_option_storage_window());

    //
    // No USB MIDI host (removed for FPGA space): keep the TUSB322 CC controller
    // with its terminations disabled, so the port never acts as a host / DFP
    // (also avoids the VCONN back-power edge case on early R5.1 boards).
    //

    let i2c0 = I2C0_BUS.init(hal::i2c::bus(I2c0::new(peripherals.I2C0)));
    let mut tusb322 = TUSB322Driver::new(I2cDevice::new(i2c0));
    tusb322.soft_reset().ok();
    tusb322.disable_term().ok();

    palette::ColorPalette::default().write_to_hardware(&mut display);

    let encoder = Encoder0::new(peripherals.ENCODER0);
    let pca9635 = Pca9635Driver::new(I2cDevice::new(i2c0));
    let cut = Cut::new(peripherals.CUT_PERIPH);
    // Options: defaults, then the system save.
    let opts = init_view();
    let flash_persist_opt = init_flash_persist(flash, window, opts);
    let app = init_app(opts,
        |opts| ui::UI::new(opts, TICK_PERIOD_MS, encoder, pca9635, pmod), cut);

    handler!(tick_isr = || tick_handler(app));

    irq::scope(|s| {

        s.register(tick::Interrupt::TICK, tick_isr);

        tick::enable(TICK_PERIOD_MS);

        let h_active = display.size().width;
        let v_active = display.size().height;
        // menu colours (MISC theme), written on change
        let mut theme: Option<Theme> = None;

        loop {

            let (draw_options, save_opts, wipe_opts, status) = critical_section::with(|cs| {
                let mut app = app.borrow_ref_mut(cs);
                copy_opts(opts, &app.ui.opts);
                let save_opts = app.ui.opts.misc.save_opts.poll();
                let wipe_opts = app.ui.opts.misc.wipe_opts.poll();
                let status = app.status;

                (app.ui.draw() || app.ui.encoder_recently_touched(MENU_SHOW_MS)
                     || app.uptime_ms.wrapping_sub(app.played_ms) < MENU_SHOW_MS,
                 save_opts,
                 wipe_opts,
                 status)
            });

            // MIDI dump (MISC serial-debug), queued by the tick ISR
            let midi_words = critical_section::with(|cs| {
                core::mem::take(&mut app.borrow_ref_mut(cs).midi_log)
            });
            for w in midi_words.iter() {
                info!("midi: 0x{:x} 0x{:x} 0x{:x}", w & 0xFF, (w >> 8) & 0xFF, (w >> 16) & 0xFF);
            }

            // core time report (CORE_TIME_WINDOW_MS), queued by the tick ISR
            let core_log = critical_section::with(|cs| app.borrow_ref_mut(cs).core_log.take());
            if let Some(c) = core_log {
                let (wu, wt) = cycles_us(c.win);
                let (au, at) = cycles_us(c.all);
                info!("core: max {}.{} us (1 s{}), {}.{} us (boot), {} over 20.8 us, {} late",
                      wu, wt, if c.keys { ", keys" } else { "" }, au, at, c.over, c.late);
            }

            if save_opts {
                if let Some(ref mut flash_persist) = flash_persist_opt {
                    if let Err(e) = flash_persist.save_options(&*opts) {
                        error!("failed to save options: {e:?}");
                    }
                }
            }

            if wipe_opts {
                critical_section::with(|cs| {
                    let mut app = app.borrow_ref_mut(cs);
                    app.ui.opts = Opts::default();
                    if let Some(ref mut flash_persist) = flash_persist_opt {
                        if let Err(e) = flash_persist.erase_all() {
                            error!("failed to erase options: {e:?}");
                        }
                    }
                });
            }

            #[cfg(feature = "stack_watch")]
            {
                tiliqua_fw::stack_watch::scan();
                let now = critical_section::with(|cs| app.borrow_ref(cs).uptime_ms);
                tiliqua_fw::stack_watch::report(now, 10_000);
            }

            let on_help_page = opts.tracker.page.value == Page::Help;
            #[cfg(feature = "sim_pages")]
            DRAWS.fetch_add(1, portable_atomic::Ordering::Relaxed);

            if theme != Some(opts.misc.theme.value) {
                theme = Some(opts.misc.theme.value);
                tiliqua_fw::theme::apply(opts.misc.theme.value, &mut display);
            }

            if draw_options || tiliqua_fw::panel::stays(opts.tracker.page.value) {
                if on_help_page {
                    draw::draw_options(&mut display, &*opts, h_active/2-30, v_active-100,
                                       HUE).ok();
                } else {
                    tiliqua_fw::panel::draw_menu(&mut display, opts, &status, (h_active / 2) as i32,
                                                 (v_active / 2) as i32, HUE).ok();
                }
                draw::draw_name(&mut display, h_active/2, v_active-50, HUE,
                                &bootinfo.manifest.name, &bootinfo.manifest.tag, &modeline).ok();
            }

            if on_help_page {
                draw::draw_help_page(&mut display,
                    MODULE_DOCSTRING,
                    bootinfo.manifest.help.as_ref(),
                    h_active,
                    v_active,
                    opts.help.scroll.value,
                    HUE).ok();
                persist.set_persistence(PERSIST_HELP);
            } else {
                persist.set_persistence(PERSIST);
            }
        }
    })
}
