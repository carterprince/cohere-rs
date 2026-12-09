//! Push-to-talk dictation daemon.
//!
//! Hold the hotkey (F14; remap a convenient key to it with udev hwdb) to record from the
//! default PipeWire source, release to transcribe, and the text is pasted into the focused window:
//! it is put on the clipboard, Shift+Insert is sent through ydotool, then the previous clipboard
//! contents are restored. Escape while recording discards the recording.

use anyhow::{Context, Result};
use evdev::{EventType, KeyCode};
use std::collections::HashSet;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const HOTKEY: KeyCode = KeyCode::KEY_F14;
const CANCEL: KeyCode = KeyCode::KEY_ESC;
const MIN_AUDIO_S: f64 = 0.25;

enum Ev {
    Down(KeyCode),
    Up(KeyCode),
}

/// Watch /dev/input and read key events from every device that has the hotkey, including ones
/// plugged in (or created through uinput) later.
fn watch_inputs(tx: Sender<Ev>) {
    let open: Arc<Mutex<HashSet<PathBuf>>> = Arc::default();
    let mut last: Vec<PathBuf> = vec![];
    loop {
        let mut now: Vec<PathBuf> = std::fs::read_dir("/dev/input")
            .map(|d| d.flatten().map(|e| e.path()).collect())
            .unwrap_or_default();
        now.sort();
        if now != last {
            for (path, mut dev) in evdev::enumerate() {
                if open.lock().unwrap().contains(&path) || !dev.supported_keys().is_some_and(|k| k.contains(HOTKEY)) {
                    continue;
                }
                eprintln!("input: {} ({})", path.display(), dev.name().unwrap_or("?"));
                open.lock().unwrap().insert(path.clone());
                let (tx, open) = (tx.clone(), open.clone());
                thread::spawn(move || {
                    'read: while let Ok(events) = dev.fetch_events() {
                        for e in events {
                            if e.event_type() != EventType::KEY {
                                continue;
                            }
                            let k = KeyCode(e.code());
                            if k != HOTKEY && k != CANCEL {
                                continue;
                            }
                            let ev = match e.value() {
                                1 => Ev::Down(k),
                                0 => Ev::Up(k),
                                _ => continue, // autorepeat
                            };
                            if tx.send(ev).is_err() {
                                break 'read;
                            }
                        }
                    }
                    open.lock().unwrap().remove(&path);
                });
            }
            last = now;
        }
        thread::sleep(Duration::from_millis(1000));
    }
}

struct Recording {
    child: Child,
    reader: JoinHandle<Vec<u8>>,
    started: Instant,
}

impl Recording {
    fn start() -> Result<Self> {
        let mut child = Command::new("pw-record")
            .args(["--rate", "16000", "--channels", "1", "--format", "s16", "-"])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .context("spawn pw-record")?;
        let mut out = child.stdout.take().unwrap();
        let reader = thread::spawn(move || {
            let mut buf = vec![];
            let _ = out.read_to_end(&mut buf);
            buf
        });
        Ok(Self { child, reader, started: Instant::now() })
    }

    /// Stop (SIGINT lets pw-record flush what it has) and return the samples.
    fn stop(mut self) -> Vec<f32> {
        unsafe { libc::kill(self.child.id() as i32, libc::SIGINT) };
        let buf = self.reader.join().unwrap_or_default();
        let _ = self.child.wait();
        decode_s16(&buf)
    }

    fn cancel(mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = self.reader.join();
    }
}

/// pw-record writes to stdout as AU (".snd", big-endian header: data offset, size, encoding 3 =
/// 16-bit big-endian PCM); fall back to raw little-endian if there's no header.
fn decode_s16(buf: &[u8]) -> Vec<f32> {
    let be = |i: usize| u32::from_be_bytes([buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]) as usize;
    if buf.len() >= 24 && &buf[..4] == b".snd" {
        let off = be(4).min(buf.len());
        buf[off..].chunks_exact(2).map(|b| i16::from_be_bytes([b[0], b[1]]) as f32 / 32768.0).collect()
    } else {
        buf.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0).collect()
    }
}

fn run(cmd: &str, args: &[&str], input: Option<&[u8]>) -> Option<Vec<u8>> {
    let mut c = Command::new(cmd)
        .args(args)
        .stdin(if input.is_some() { Stdio::piped() } else { Stdio::null() })
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    if let Some(i) = input {
        c.stdin.take()?.write_all(i).ok()?;
    }
    let o = c.wait_with_output().ok()?;
    o.status.success().then_some(o.stdout)
}

/// Set the clipboard. wl-copy forks a server that keeps serving the selection, so its stdout must
/// not be a pipe we read (that would block until the selection is replaced).
fn set_clipboard(args: &[&str], data: &[u8]) -> bool {
    let Ok(mut c) = Command::new("wl-copy").args(args).stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::null()).spawn() else {
        return false;
    };
    if let Some(mut i) = c.stdin.take() {
        let _ = i.write_all(data);
    }
    c.wait().is_ok_and(|s| s.success())
}

/// Wait until the selection holds `data` (up to ~0.5 s).
fn selection_is(primary: bool, data: &[u8]) -> bool {
    let args: &[&str] = if primary { &["1", "wl-paste", "--primary", "--no-newline"] } else { &["1", "wl-paste", "--no-newline"] };
    for _ in 0..25 {
        if run("timeout", args, None).is_some_and(|d| d == data) {
            return true;
        }
        thread::sleep(Duration::from_millis(20));
    }
    false
}

/// Current contents of a selection (plain text if offered, else its first type).
fn save_selection(primary: bool) -> Option<(String, Vec<u8>)> {
    let p: &[&str] = if primary { &["--primary"] } else { &[] };
    let types = run("timeout", &[&["1", "wl-paste", "--list-types"], p].concat(), None)?;
    let types = String::from_utf8_lossy(&types).lines().map(str::to_owned).collect::<Vec<_>>();
    let ty = types.iter().find(|t| *t == "text/plain;charset=utf-8").or(types.first())?.clone();
    let data = run("timeout", &[&["1", "wl-paste", "--no-newline", "-t", &ty], p].concat(), None)?;
    Some((ty, data))
}

fn restore_selection(primary: bool, saved: Option<(String, Vec<u8>)>) {
    let p: &[&str] = if primary { &["--primary"] } else { &[] };
    match saved {
        Some((ty, data)) => set_clipboard(&[&["-t", &ty], p].concat(), &data),
        None => set_clipboard(&[&["--clear"], p].concat(), &[]),
    };
}

/// Paste `text` into the focused window without leaving it on the clipboard. Both the clipboard
/// and the primary selection are set, since some apps (terminals) paste primary on Shift+Insert.
fn paste(text: &str) {
    let (clip, prim) = (save_selection(false), save_selection(true));
    let data = text.as_bytes();
    let ok = set_clipboard(&[], data) && set_clipboard(&["--primary"], data);
    if !ok || !selection_is(false, data) || !selection_is(true, data) {
        eprintln!("could not set the clipboard/primary selection; not pasting");
    } else if run("ydotool", &["key", "42:1", "110:1", "110:0", "42:0"], None).is_none() {
        // KEY_LEFTSHIFT (42) + KEY_INSERT (110)
        eprintln!("ydotool failed (is ydotoold running?)");
    }
    thread::sleep(Duration::from_millis(500));
    restore_selection(false, clip);
    restore_selection(true, prim);
}

/// `transcribe` maps 16 kHz mono samples to text.
pub fn main(transcribe: &mut dyn FnMut(&[f32]) -> Result<String>, dry_run: bool) -> Result<()> {
    // Warm up (kernels, GPU buffers) so the first dictation isn't slow.
    transcribe(&vec![0.0; 16000])?;

    let (tx, rx) = channel();
    thread::spawn(move || watch_inputs(tx));
    let (out_tx, out_rx) = channel::<String>();
    thread::spawn(move || out_rx.iter().filter(|_| !dry_run).for_each(|t| paste(&t)));
    eprintln!("ready: hold F14 to dictate, Escape cancels");

    let mut rec: Option<Recording> = None;
    for ev in rx {
        match ev {
            Ev::Down(HOTKEY) if rec.is_none() => match Recording::start() {
                Ok(r) => rec = Some(r),
                Err(e) => eprintln!("record: {e:#}"),
            },
            Ev::Down(CANCEL) => {
                if let Some(r) = rec.take() {
                    r.cancel();
                    eprintln!("cancelled");
                }
            }
            Ev::Up(HOTKEY) => {
                let Some(r) = rec.take() else { continue };
                let held = r.started.elapsed().as_secs_f64();
                let pcm = r.stop();
                let audio_s = pcm.len() as f64 / 16000.0;
                if audio_s < MIN_AUDIO_S {
                    eprintln!("ignored {held:.2} s press ({audio_s:.2} s audio)");
                    continue;
                }
                let t = Instant::now();
                match transcribe(&pcm) {
                    Ok(text) => {
                        eprintln!("{audio_s:.2} s audio -> {:.0} ms: {text:?}", t.elapsed().as_secs_f64() * 1e3);
                        if !text.is_empty() {
                            let _ = out_tx.send(text);
                        }
                    }
                    Err(e) => eprintln!("transcribe: {e:#}"),
                }
            }
            _ => {}
        }
    }
    Ok(())
}
