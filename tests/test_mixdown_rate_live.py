"""Live (EARSHOT_LIVE=1): a process playing to 44.1 kHz devices is captured at 44.1 kHz, full length.

Regression 2026-12-08: a process playing to two 44.1 kHz Loopback devices (one private aggregate) got a stereo
mixdown tap whose format says 48 kHz, while its aggregate ran on the 44.1 kHz clock. The ring took the tap's 48 kHz,
the rate check stalled it ("format" hole) and 469 ms of 3 s came back. Nothing is heard: the test's own player plays
into a private aggregate of Loopback devices (as they are, 44.1 kHz), destroyed when the player exits.
"""
import json
import os
import random
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from earshot import analysis

LIVE = pytest.mark.skipif(os.environ.get("EARSHOT_LIVE") != "1", reason="live capture: set EARSHOT_LIVE=1")
BIN = Path(__file__).resolve().parents[1] / "capture/.build/release/earshot-capture"
LOOPBACK = ("Loopback Audio", "Loopback Audio 2")

PLAYER = r"""
// A PRIVATE aggregate of the given devices (dies with this process); a tone on stream 0 ch 0, the rest silent.
// usage: player <freq> <seconds> <uid>...
import CoreAudio
import Foundation
let a = CommandLine.arguments
let (freq, secs, uids) = (Double(a[1])!, Double(a[2])!, Array(a[3...]))
func chk(_ s: OSStatus, _ w: String) { if s != 0 { FileHandle.standardError.write("\(w) failed \(s)\n".data(using: .utf8)!); exit(2) } }
let desc: [String: Any] = [kAudioAggregateDeviceNameKey: "earshot-rate-test", kAudioAggregateDeviceUIDKey: "earshot-rate-test-\(getpid())",
    kAudioAggregateDeviceIsPrivateKey: true, kAudioAggregateDeviceIsStackedKey: false, kAudioAggregateDeviceMainSubDeviceKey: uids[0],
    kAudioAggregateDeviceSubDeviceListKey: uids.enumerated().map { [kAudioSubDeviceUIDKey: $1, kAudioSubDeviceDriftCompensationKey: $0 > 0 ? 1 : 0] as [String: Any] }]
var agg = AudioObjectID(0)
chk(AudioHardwareCreateAggregateDevice(desc as CFDictionary, &agg), "create aggregate")
signal(SIGTERM) { _ in AudioHardwareDestroyAggregateDevice(agg); exit(0) }
Thread.sleep(forTimeInterval: 0.3)
var rate = 0.0; var sz = UInt32(8)
var addr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyNominalSampleRate, mScope: kAudioObjectPropertyScopeGlobal, mElement: 0)
chk(AudioObjectGetPropertyData(agg, &addr, 0, nil, &sz, &rate), "rate")
var ph = 0.0
let g = Float(pow(10, -20.0 / 20))
var proc: AudioDeviceIOProcID?
chk(AudioDeviceCreateIOProcIDWithBlock(&proc, agg, nil) { _, _, _, out, _ in
    let abl = UnsafeMutableAudioBufferListPointer(out)
    for b in abl { memset(b.mData, 0, Int(b.mDataByteSize)) }
    guard let b0 = abl.first, let d = b0.mData else { return }
    let c0 = Int(b0.mNumberChannels), n = Int(b0.mDataByteSize) / 4 / c0, p = d.assumingMemoryBound(to: Float.self)
    for i in 0..<n { p[i * c0] = g * Float(sin(ph)); ph += 2 * .pi * freq / rate }
    ph = ph.truncatingRemainder(dividingBy: 2 * .pi)
}, "ioproc")
var oaddr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyStreams, mScope: kAudioObjectPropertyScopeOutput, mElement: 0)
var ssz = UInt32(0); AudioObjectGetPropertyDataSize(agg, &oaddr, 0, nil, &ssz)
chk(AudioDeviceStart(agg, proc), "start")
print("{\"pid\": \(getpid()), \"rate\": \(rate), \"output_streams\": \(Int(ssz) / 4)}"); fflush(stdout)
Thread.sleep(forTimeInterval: secs)
AudioDeviceStop(agg, proc); AudioDeviceDestroyIOProcID(agg, proc!); AudioHardwareDestroyAggregateDevice(agg)
print("{\"destroyed\": true}")
"""


def _uids():
    devs = json.loads(subprocess.run([str(BIN), "devices"], capture_output=True, text=True, check=True).stdout)
    devs = devs if isinstance(devs, list) else devs.get("devices", [])
    by = {d.get("name"): d for d in devs}
    if not all(n in by and by[n].get("sample_rate") == 44100 for n in LOOPBACK):
        pytest.skip(f"needs {LOOPBACK} present at 44.1 kHz (never changed by this test)")
    return [by[n]["uid"] for n in LOOPBACK]


def _tone(x, sr):
    """(frequency Hz by parabolic peak interpolation, sine peak level dBFS from RMS: the channel holds only the tone)."""
    w = np.hanning(len(x))
    s = np.abs(np.fft.rfft(x * w))
    k = int(np.argmax(s[1:])) + 1
    a, b, c = np.log(s[k - 1:k + 2] + 1e-30)
    f = (k + 0.5 * (a - c) / (a - 2 * b + c)) * sr / len(x)
    return f, 20 * np.log10(np.sqrt(2 * np.mean(x ** 2)) + 1e-12)


@LIVE
@pytest.mark.parametrize("ndev,mode", [(2, "stereo_mixdown"), (1, "native")])
def test_live_44k_process_is_captured_full_length_at_its_clock_rate(tmp_path, ndev, mode):
    uids = _uids()[:ndev]
    src = tmp_path / "player.swift"
    src.write_text(PLAYER)
    exe = tmp_path / "player"
    subprocess.run(["swiftc", "-O", str(src), "-o", str(exe)], check=True, capture_output=True, timeout=600)
    freq, secs = random.uniform(300, 2500), 3.0
    pl = subprocess.Popen([str(exe), f"{freq:.3f}", str(secs + 3), *uids], stdout=subprocess.PIPE, text=True)
    try:
        head = json.loads(pl.stdout.readline())
        assert head["rate"] == 44100 and head["output_streams"] == ndev
        out = tmp_path / "cap.wav"
        rec = subprocess.run([str(BIN), "record", "--pid", str(head["pid"]), "--seconds", str(secs), "--out", str(out)],
                             capture_output=True, text=True, timeout=60)
        meta = json.loads(rec.stdout)
    finally:
        rest = pl.communicate(timeout=30)[0]
    assert json.loads(rest.splitlines()[-1]) == {"destroyed": True}  # the private aggregate is gone
    assert meta.get("ok"), meta
    assert meta["tap_mode"] == mode, meta
    assert not meta["capture_holes"], meta["capture_holes"]  # no format (or any) hole
    assert meta["sample_rate"] == 44100 and "warning_short" not in meta, meta
    x, sr = sf.read(str(out), dtype="float64", always_2d=True)
    assert sr == 44100 and len(x) >= int(0.99 * secs * sr), (sr, len(x))
    f, db = _tone(x[:, 0], sr)
    print(f"\n{mode}: freq {freq:.2f} -> {f:.2f} Hz, level {db:.2f} dBFS, {len(x)} frames")
    assert abs(f - freq) < 0.5, (f, freq)     # a 48k-labelled 44.1k stream reads 8.8% sharp
    assert abs(db + 20) < 0.5, db
    assert analysis.clicks(x, sr)["count"] == 0
    assert analysis.dropouts(x, sr)["count"] == 0
