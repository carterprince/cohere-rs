//! Push-to-talk dictation daemon.
//!
//! Hold the hotkey (F14; remap a convenient key to it with udev hwdb) to record from the
//! default PipeWire source, release to transcribe, and the text is pasted into the focused window:
//! it is put on the clipboard (xclip through XWayland, which unlike wl-copy needs no focus;
//! wl-clipboard without an X display), Shift+Insert is sent through ydotool, then the previous
//! clipboard contents are restored. Escape while recording discards the recording. The last
//! HISTORY_KEEP dictations are kept as WAV + transcript in `~/.local/share/cohere-rs/history`.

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
/// Dictations kept in the history directory (16 kHz WAV + transcript each), oldest deleted first.
const HISTORY_KEEP: usize = 300;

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

/// Clipboard access. GNOME has no Wayland data-control protocol, so wl-copy/wl-paste must grab
/// keyboard focus with a hidden surface on every call, which flickers the focused window. Through
/// XWayland, xclip needs no focus and Mutter mirrors the X selections to Wayland. wl-clipboard is
/// the fallback when there is no X display.
fn use_x() -> bool {
    static X: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *X.get_or_init(|| std::env::var_os("DISPLAY").is_some() && run("xclip", &["-version"], None).is_some())
}

fn sel(primary: bool) -> &'static str {
    if primary { "primary" } else { "clipboard" }
}

/// Set a selection. The setter forks a server that keeps serving the selection, so its stdout must
/// not be a pipe we read (that would block until the selection is replaced).
fn set_selection(primary: bool, ty: Option<&str>, data: &[u8]) -> bool {
    let mut args: Vec<&str> = if use_x() { vec!["-selection", sel(primary), "-i"] } else if primary { vec!["--primary"] } else { vec![] };
    if let Some(t) = ty {
        args.extend(["-t", t]);
    }
    let Ok(mut c) = Command::new(if use_x() { "xclip" } else { "wl-copy" }).args(&args).stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::null()).spawn() else {
        return false;
    };
    if let Some(mut i) = c.stdin.take() {
        let _ = i.write_all(data);
    }
    c.wait().is_ok_and(|s| s.success())
}

/// Read a selection, as type `ty` (or the default text type).
fn get_selection(primary: bool, ty: Option<&str>) -> Option<Vec<u8>> {
    let mut args: Vec<&str> = vec!["1"];
    if use_x() {
        args.extend(["xclip", "-selection", sel(primary), "-o"]);
    } else {
        args.extend(["wl-paste", "--no-newline"]);
        if primary {
            args.push("--primary");
        }
    }
    if let Some(t) = ty {
        args.extend(["-t", t]);
    }
    run("timeout", &args, None)
}

/// Wait until the selection holds `data` (up to ~0.5 s).
fn selection_is(primary: bool, data: &[u8]) -> bool {
    for _ in 0..25 {
        if get_selection(primary, None).is_some_and(|d| d == data) {
            return true;
        }
        thread::sleep(Duration::from_millis(20));
    }
    false
}

/// Current contents of a selection (UTF-8 text if offered, else its first MIME type).
fn save_selection(primary: bool) -> Option<(String, Vec<u8>)> {
    let types = if use_x() {
        run("timeout", &["1", "xclip", "-selection", sel(primary), "-t", "TARGETS", "-o"], None)?
    } else {
        run("timeout", &[&["1", "wl-paste", "--list-types"][..], if primary { &["--primary"][..] } else { &[] }].concat(), None)?
    };
    let types = String::from_utf8_lossy(&types).lines().map(str::to_owned).collect::<Vec<_>>();
    let ty = types.iter().find(|t| *t == "text/plain;charset=utf-8").or(types.iter().find(|t| t.contains('/')))?.clone();
    let data = get_selection(primary, Some(&ty))?;
    Some((ty, data))
}

fn restore_selection(primary: bool, saved: Option<(String, Vec<u8>)>) {
    match saved {
        Some((ty, data)) => set_selection(primary, Some(&ty), &data),
        None if use_x() => set_selection(primary, None, &[]),
        None => run("wl-copy", &[&["--clear"][..], if primary { &["--primary"][..] } else { &[] }].concat(), None).is_some(),
    };
}

/// Paste `text` into the focused window without leaving it on the clipboard. Both the clipboard
/// and the primary selection are set, since some apps (terminals) paste primary on Shift+Insert.
fn paste(text: &str) {
    let (clip, prim) = (save_selection(false), save_selection(true));
    let data = text.as_bytes();
    let ok = set_selection(false, None, data) && set_selection(true, None, data);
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

/// Clean up a recording before transcription (and saving): drop the first 50 ms, where some microphones
/// (e.g. AMD laptop digital mics, which are suspended between recordings) put a loud wake-up burst, and
/// remove DC offset with a one-pole high-pass (~12 Hz at 16 kHz; speech is untouched). Those mics can sit at
/// a fifth of full scale, which makes players pop on every pause/play.
fn condition(pcm: &mut Vec<f32>) {
    pcm.drain(..pcm.len().min(800));
    let Some(&first) = pcm.first() else { return };
    let (mut prev_x, mut prev_y) = (first, 0.0f32);
    for x in pcm.iter_mut() {
        let y = *x - prev_x + 0.995 * prev_y;
        prev_x = *x;
        prev_y = y;
        *x = y;
    }
}

/// `$XDG_DATA_HOME/cohere-rs/history` (default `~/.local/share/cohere-rs/history`).
fn history_dir() -> Option<PathBuf> {
    let data = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))?;
    Some(data.join("cohere-rs/history"))
}

/// Save a dictation as `<local time>.wav` (16 kHz mono s16) + `<local time>.txt` (the transcript),
/// then delete the oldest beyond HISTORY_KEEP. Names sort chronologically.
fn save_history(pcm: &[f32], text: &str) -> Result<()> {
    let dir = history_dir().context("no home directory")?;
    std::fs::create_dir_all(&dir)?;
    let stamp = run("date", &["+%Y%m%d-%H%M%S-%3N"], None).context("date")?;
    let stamp = String::from_utf8_lossy(&stamp).trim().to_string();
    let data: Vec<u8> = pcm.iter().flat_map(|&x| ((x.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes()).collect();
    let mut wav = Vec::with_capacity(44 + data.len());
    wav.extend(b"RIFF");
    wav.extend((36 + data.len() as u32).to_le_bytes());
    wav.extend(b"WAVEfmt ");
    wav.extend(16u32.to_le_bytes());
    wav.extend(1u16.to_le_bytes()); // PCM
    wav.extend(1u16.to_le_bytes()); // mono
    wav.extend(16000u32.to_le_bytes());
    wav.extend((16000u32 * 2).to_le_bytes());
    wav.extend(2u16.to_le_bytes());
    wav.extend(16u16.to_le_bytes());
    wav.extend(b"data");
    wav.extend((data.len() as u32).to_le_bytes());
    wav.extend(data);
    std::fs::write(dir.join(format!("{stamp}.wav")), wav)?;
    std::fs::write(dir.join(format!("{stamp}.txt")), format!("{text}\n"))?;
    let mut clips: Vec<PathBuf> = std::fs::read_dir(&dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "wav"))
        .collect();
    clips.sort();
    for old in &clips[..clips.len().saturating_sub(HISTORY_KEEP)] {
        let _ = std::fs::remove_file(old);
        let _ = std::fs::remove_file(old.with_extension("txt"));
    }
    Ok(())
}

/// The model marks yelled words with square brackets (`it's [popping off]!`); paste them in caps
/// without the brackets (`it's POPPING OFF!`). Scanning left to right, a `[` opens a span that the
/// next `]` closes; brackets inside a span, a `]` outside one and a `[` never closed are strays.
/// Only closed spans are capitalized, and every bracket is dropped from the pasted text. History
/// keeps the raw text, which the labeler shows for editing.
fn yell(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut caps = vec![false; chars.len()];
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '[' {
            if let Some(len) = chars[i + 1..].iter().position(|&c| c == ']') {
                let close = i + 1 + len;
                caps[i..close].fill(true);
                i = close + 1;
                continue;
            }
            break; // no `]` after this `[`: nothing more to capitalize
        }
        i += 1;
    }
    let mut out = String::with_capacity(text.len());
    for (&c, &cap) in chars.iter().zip(&caps) {
        match c {
            '[' | ']' => {}
            _ if cap => out.extend(c.to_uppercase()),
            _ => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn yell() {
        let y = super::yell;
        assert_eq!(y("it's [popping off]!"), "it's POPPING OFF!");
        assert_eq!(y("[cope]! [cope]!"), "COPE! COPE!");
        assert_eq!(y("[lock in, dude]!"), "LOCK IN, DUDE!");
        assert_eq!(y("[let's [fucking [go]!"), "LET'S FUCKING GO!");
        assert_eq!(y("okay, let's see it. [holy fucking [coal]!"), "okay, let's see it. HOLY FUCKING COAL!");
        assert_eq!(y("[a [b] c]"), "A B c");
        assert_eq!(y("no brackets"), "no brackets");
        assert_eq!(y("open [only"), "open only");
        assert_eq!(y("a ] b [c] d"), "a  b C d");
        assert_eq!(y("[x]] y"), "X y");
        assert_eq!(y("[a] then [b"), "A then b");
    }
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
                let mut pcm = r.stop();
                condition(&mut pcm);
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
                            let _ = out_tx.send(yell(&text));
                        }
                        if let Err(e) = save_history(&pcm, &text) {
                            eprintln!("history: {e:#}");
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
