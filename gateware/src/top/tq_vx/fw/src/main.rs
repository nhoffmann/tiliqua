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
use opts::cc_map::{MidiCcMapper, CcMapMode};

use tiliqua_hal::embedded_graphics::prelude::*;

use opts::persistence::*;
use hal::pca9635::Pca9635Driver;
use hal::tusb322::{TUSB322Driver, TUSB322Mode, AttachedState, AccessoryType};
use hal::i2c::{I2cBus, I2cDevice};
use static_cell::StaticCell;

use embassy_embedded_hal::flash::partition::BlockingPartition;

pub const TICK_PERIOD_MS: u32 = 5;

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
fn sim_step_pages(opts: &mut Opts) -> bool {
    use portable_atomic::{AtomicU32, Ordering};
    const SIM_PAGE_TICKS: u32 = 80; // 400 ms per page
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
        // Plain &mut App: option reads borrow `app.ui.opts` while `app.vx` is
        // written (disjoint fields), no Opts copies on the shared stack.
        let app = &mut *app;

        app.ui.update();
        app.uptime_ms = app.uptime_ms.wrapping_add(TICK_PERIOD_MS);
        #[cfg(feature = "sim_pages")]
        if sim_step_pages(&mut app.ui.opts) {
            app.ui.external_modify();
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
            let midi_word = app.vx.midi_read();
            if midi_word == 0 {
                break;
            }
            app.ui.midi_activity();

            let bytes = [
                (midi_word & 0xFF) as u8,
                ((midi_word >> 8) & 0xFF) as u8,
                ((midi_word >> 16) & 0xFF) as u8,
            ];
            if let Ok(MidiMessage::ControlChange(_, cc, val)) = MidiMessage::try_parse_slice(&bytes) {
                if let Some(action) = app.cc_mapper.process(cc.into(), val.into()) {
                    last_cc_index = Some(action.global_index);
                    apply_cc_action(&mut app.ui.opts, &action);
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

        let opts = &app.ui.opts;
        app.vx.set_param(P_OUT_LEVEL, opts.out.level.value as i32);
        app.vx.set_midi_channel_filter(opts.misc.midi_ch.value.to_filter());
    });
}

fn global_index(opts: &Opts, opt: &dyn OptionTrait) -> usize {
    let key = opt.key().value();
    opts.all().enumerate()
        .find(|(_, o)| o.key().value() == key)
        .expect("cc_map: option key not found").0
}

fn apply_cc_action(opts: &mut Opts, action: &opts::cc_map::CcAction) {
    if let Some(opt) = opts.all_mut().nth(action.global_index) {
        match action.mode {
            CcMapMode::Absolute => { opt.set_from_cc(action.cc_value); }
        }
    }
}

/// Fixed CC map for the skeleton; becomes the editable mapping matrix later.
fn build_cc_mapper(opts: &Opts) -> MidiCcMapper {
    let mut m = MidiCcMapper::new();
    m.add(7, global_index(opts, &opts.out.level), CcMapMode::Absolute);
    m
}

static I2C0_BUS: StaticCell<I2cBus<I2c0>> = StaticCell::new();

type Ui = ui::UI<Encoder0, EurorackPmod0, I2cDevice<'static, I2c0>, Opts>;

struct App {
    ui: Ui,
    vx: Vx,
    cc_mapper: MidiCcMapper,
    uptime_ms: u32,
    // raw MIDI words for the `serial-debug` dump, printed by the main loop
    midi_log: heapless::Deque<u32, 16>,
}

impl App {
    pub fn new(ui: Ui, mut vx: Vx) -> Self {
        let cc_mapper = build_cc_mapper(&ui.opts);
        vx.usb_host_midi(1, 1);
        vx.usb_host_vbus(false); // default, but set anyway...
        Self {
            ui,
            vx,
            cc_mapper,
            uptime_ms: 0,
            midi_log: heapless::Deque::new(),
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
fn init_app(opts: &Opts, make_ui: impl FnOnce(Opts) -> Ui, vx: Vx)
            -> &'static Mutex<RefCell<App>> {
    APP.init(Mutex::new(RefCell::new(App::new(make_ui(opts.clone()), vx))))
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

    // sim_vx.cpp waits for this line (start mark)
    info!("Hello from TQ-VX!");

    let bootinfo = init_bootinfo();
    let modeline = bootinfo.modeline.clone().maybe_override_fixed(
        FIXED_MODELINE, CLOCK_DVI_HZ);
    let mut display = hal::new_framebuffer!(peripherals, modeline.clone());

    let mut i2c1 = I2c1::new(peripherals.I2C1);
    let mut pmod = EurorackPmod0::new(peripherals.PMOD0_PERIPH);
    calibration::CalibrationConstants::load_or_default(&mut i2c1, &mut pmod);

    let flash = FLASH.init(FlashMutex::new(RefCell::new(spiflash)));
    let window = bootinfo.manifest.get_option_storage_window();

    //
    // Configure TUSB322 (CC controller) in DFP/Host mode
    // This is needed if Tiliqua is connected to a device with a true USB-C to USB-C cable.
    // It is also used for detecting (and preventing) applying VBUS if we have a host/host
    // connection.
    //

    let i2c0 = I2C0_BUS.init(hal::i2c::bus(I2c0::new(peripherals.I2C0)));
    let mut tusb322 = TUSB322Driver::new(I2cDevice::new(i2c0));
    tusb322.soft_reset().ok();
    tusb322.disable_term().ok();

    palette::ColorPalette::default().write_to_hardware(&mut display);

    let encoder = Encoder0::new(peripherals.ENCODER0);
    let pca9635 = Pca9635Driver::new(I2cDevice::new(i2c0));
    let vx = Vx::new(peripherals.VX_PERIPH);
    // Options: defaults, then the saved options.
    let opts = init_view();
    let flash_persist_opt = init_flash_persist(flash, window, opts);
    let app = init_app(opts,
        |opts| ui::UI::new(opts, TICK_PERIOD_MS, encoder, pca9635, pmod), vx);

    handler!(tick_isr = || tick_handler(app));

    irq::scope(|s| {

        s.register(tick::Interrupt::TICK, tick_isr);

        tick::enable(TICK_PERIOD_MS);

        let h_active = display.size().width;
        let v_active = display.size().height;

        let mut last_attached_state = AttachedState::NotAttached;
        let mut last_opt_host_enabled = false;

        loop {

            let (draw_options, save_opts, wipe_opts, _now) = critical_section::with(|cs| {
                let mut app = app.borrow_ref_mut(cs);
                copy_opts(opts, &app.ui.opts);
                let save_opts = app.ui.opts.misc.save_opts.poll();
                let wipe_opts = app.ui.opts.misc.wipe_opts.poll();
                let now = app.uptime_ms;

                // USB Host: Disable DFP terminations if `MISC->usb-host` option is off
                //
                // This stops us supplying VCONN on the CC pins for e-tagged cables, fixing an
                // edge case where we may backpower VBUS due to the following bug on
                // early Tiliqua R5.1s: https://github.com/apfaudio/tiliqua-hardware/issues/1

                let opt_host_enabled = app.ui.opts.misc.usb_host.value == UsbHost::On;
                if last_opt_host_enabled != opt_host_enabled {
                    if opt_host_enabled {
                        tusb322.soft_reset().ok();
                        tusb322.set_mode(TUSB322Mode::Dfp).ok();
                    } else {
                        tusb322.disable_term().ok();
                        app.vx.usb_host_vbus(false);
                    }
                }
                last_opt_host_enabled = opt_host_enabled;

                // Type-C hotplugging detection
                //
                // Only enable VBUS if the TUSB322 Type-C controller says we are attached as:
                // - Attached.SRC
                // - Attached.ACCESSORY && AccessoryType.DebugDfp
                //
                // Due to the same hardware bug as above, Tiliqua's host port in DFP mode may
                // have the TUSB322I see some rare adapter combinations as `DebugDfp` accessories,
                // rather than `Attached.SRC`. To work around this, we still power VBUS on `DebugDfp`.

                if let Ok(ctrl) = tusb322.read_connection_status_control() {
                    if let Ok(conn) = tusb322.read_connection_status() {
                        if ctrl.attached_state != last_attached_state {
                            info!("USB CC hotplug: {ctrl:?} | {conn:?}");
                            last_attached_state = ctrl.attached_state;
                        }
                        let attached_src = ctrl.attached_state == AttachedState::AttachedSrc;
                        let attached_debug_dfp =
                            (ctrl.attached_state == AttachedState::AttachedAccessory) &&
                            (conn.accessory == AccessoryType::DebugDfp);
                        app.vx.usb_host_vbus(opt_host_enabled && (attached_src || attached_debug_dfp));
                    }
                }

                (app.ui.draw() || app.ui.encoder_recently_touched(MENU_SHOW_MS),
                 save_opts,
                 wipe_opts,
                 now)
            });

            // MIDI dump (MISC serial-debug), queued by the tick ISR
            let midi_words = critical_section::with(|cs| {
                core::mem::take(&mut app.borrow_ref_mut(cs).midi_log)
            });
            for w in midi_words.iter() {
                info!("midi: 0x{:x} 0x{:x} 0x{:x}", w & 0xFF, (w >> 8) & 0xFF, (w >> 16) & 0xFF);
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
                tiliqua_fw::stack_watch::report(_now, 10_000);
            }

            let on_help_page = opts.tracker.page.value == Page::Help;

            if draw_options || on_help_page {
                if on_help_page {
                    draw::draw_options(&mut display, &*opts, h_active/2-30, v_active-100,
                                       HUE).ok();
                } else {
                    draw::draw_options(&mut display, &*opts, h_active/2-30, 175,
                                       HUE).ok();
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
