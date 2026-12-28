// Play a WAV into a chosen OUTPUT device (a virtual one such as BlackHole/Loopback): how tests inject a known
// signal into a device and capture it back. Refuses the default output unless asked, so nothing plays aloud.
//
// A plain IOProc on the device, not AVAudioEngine: the engine's output node is born on the default output, and
// switching it to another device posts a configuration change that races engine.start(). When it lands after
// start the engine stops itself and the player's completion never comes (measured 2026-11-29 on BlackHole 16ch:
// 3 of 40 plays ended with engine.isRunning false and no render time, the 7 s "did not finish" flake). Here the
// device runs only our IOProc, every frame is counted, and completion is the presentation time of the last frame.
import AVFoundation
import AudioToolbox
import CoreAudio
import Foundation
import os

/// Which file channel feeds each device output channel: channel c -> c; a mono file feeds channels 1 and 2 at
/// unity (the same signal on the first pair, as Core Audio's 1 -> 2 channel map does). -1 = silence.
func playChannelMap(fileChannels: Int, deviceChannels: Int) -> [Int] {
    (0..<deviceChannels).map { c in
        if fileChannels == 1 { return c < 2 ? 0 : -1 }
        return c < fileChannels ? c : -1
    }
}

/// Plays `url` on the output device matching `query` (uid or name) and returns when it has played back.
/// `delay` waits first with the process already a Core Audio client but doing no IO (an idle source).
public func playFile(_ url: URL, device query: String, allowDefault: Bool, delay: Double = 0) throws -> [String: Any] {
    // Output devices only: a Bluetooth headset lists its microphone as a second device with the same name.
    guard let dev = findDevice(query, in: try listDevices().filter { $0.outputChannels > 0 }) else {
        throw CaptureError("no output device matches '\(query)' (see `devices`)")
    }
    let sysOut = (try? readValue(AudioObjectID(kAudioObjectSystemObject), kAudioHardwarePropertyDefaultSystemOutputDevice,
                                 AudioObjectID(0))) ?? 0
    if !allowDefault && (dev.isDefaultOutput || dev.id == sysOut) {
        throw CaptureError("'\(dev.name)' is a default output device: playing there is audible. Pass --allow-default (daemon: allow_default) to do it anyway")
    }
    let file: AVAudioFile
    do { file = try AVAudioFile(forReading: url) } catch { throw CaptureError("cannot read '\(url.path)': \(error.localizedDescription)") }
    let fileRate = file.processingFormat.sampleRate
    let duration = Double(file.length) / fileRate
    guard duration > 0, duration <= 600 else { throw CaptureError("file must be 0-600 s long (is \(duration) s)") }
    guard let whole = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)) else {
        throw CaptureError("cannot allocate \(file.length) frames")
    }
    do { try file.read(into: whole) } catch { throw CaptureError("cannot read '\(url.path)': \(error.localizedDescription)") }

    let devRate = nominalRate(dev.id)
    guard devRate > 0 else { throw CaptureError("'\(dev.name)' reports no sample rate") }
    if let s = (try? readArray(dev.id, kAudioDevicePropertyStreams, scope: kAudioObjectPropertyScopeOutput))?.first,
       let f = try? readValue(s, kAudioStreamPropertyVirtualFormat, AudioStreamBasicDescription()),
       !(f.mFormatID == kAudioFormatLinearPCM && f.mFormatFlags & kAudioFormatFlagIsFloat != 0 && f.mBitsPerChannel == 32) {
        throw CaptureError("'\(dev.name)' does not take float32 PCM (\(f)); not supported")
    }
    // Band-limited, offline conversion to the device rate when they differ (never a per-buffer resample).
    var pcm = whole
    if devRate != fileRate {
        let cap = AVAudioFrameCount((Double(whole.frameLength) * devRate / fileRate).rounded(.up)) + 4096
        guard let fmt = AVAudioFormat(standardFormatWithSampleRate: devRate, channels: whole.format.channelCount),
              let conv = AVAudioConverter(from: whole.format, to: fmt),
              let out = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: cap)
        else { throw CaptureError("cannot convert \(fileRate) Hz to \(devRate) Hz") }
        conv.sampleRateConverterQuality = AVAudioQuality.max.rawValue
        var fed = false
        var err: NSError?
        let st = conv.convert(to: out, error: &err) { _, status in
            if fed { status.pointee = .endOfStream; return nil }
            fed = true; status.pointee = .haveData; return whole
        }
        guard st != .error else { throw CaptureError("rate conversion failed: \(err?.localizedDescription ?? "?")") }
        pcm = out
    }
    let total = Int(pcm.frameLength)
    let src = pcm.floatChannelData!
    let map = playChannelMap(fileChannels: Int(pcm.format.channelCount), deviceChannels: dev.outputChannels)

    struct Progress { var pos = 0; var firstHost: UInt64 = 0; var endHost: UInt64 = 0; var callbacks = 0 }
    let progress = OSAllocatedUnfairLock(initialState: Progress())
    let done = DispatchSemaphore(value: 0)
    let ticksPerFrame = 1 / (devRate * hostSecondsPerTick)
    var proc: AudioDeviceIOProcID?
    // nil queue: the HAL's real-time IO thread. No allocation here; `pcm` stays alive through the capture.
    let st = AudioDeviceCreateIOProcIDWithBlock(&proc, dev.id, nil) { _, _, _, outData, outTime in
        let pos = progress.withLock { $0.pos }
        var k = 0, chBase = 0
        for b in UnsafeMutableAudioBufferListPointer(outData) {
            let n = Int(b.mNumberChannels)
            guard n > 0, let p = b.mData else { chBase += n; continue }
            memset(p, 0, Int(b.mDataByteSize))
            let m = max(0, min(Int(b.mDataByteSize) / (4 * n), total - pos))
            k = max(k, m)
            let out = p.assumingMemoryBound(to: Float.self)
            for c in 0..<n where chBase + c < map.count && map[chBase + c] >= 0 {
                let s = src[map[chBase + c]] + pos
                for i in 0..<m { out[i * n + c] = s[i] }
            }
            chBase += n
        }
        let delivered = k
        let finished: Bool = progress.withLock { pr in
            pr.callbacks += 1
            guard delivered > 0 else { return false }
            if pr.pos == 0 { pr.firstHost = outTime.pointee.mHostTime }
            pr.pos += delivered
            guard pr.pos >= total else { return false }
            pr.endHost = outTime.pointee.mHostTime + UInt64((Double(delivered) * ticksPerFrame).rounded())  // last frame presented
            return true
        }
        if finished { done.signal() }
    }
    guard st == noErr, let proc else { throw CaptureError("cannot open output on '\(dev.name)' (OSStatus \(st))") }
    defer { AudioDeviceStop(dev.id, proc); AudioDeviceDestroyIOProcID(dev.id, proc) }
    if delay > 0 { Thread.sleep(forTimeInterval: delay) }
    let latency = Double(deviceLatencyFrames(dev.id, input: false)) / devRate
    try check(AudioDeviceStart(dev.id, proc), "start output on '\(dev.name)'")
    // Device start-up on a loaded machine is the only slack: the audio itself runs at the device's own rate.
    let finished = done.wait(timeout: .now() + Double(total) / devRate + 5) == .success
    let pr = progress.withLock { $0 }
    guard finished else {
        throw CaptureError(pr.callbacks == 0
            ? "output on '\(dev.name)' never started its IO within \(Int(duration + 5)) s"
            : "playback on '\(dev.name)' delivered \(pr.pos) of \(total) frames in \(Int(duration + 5)) s (\(pr.callbacks) IO cycles)")
    }
    // Return once the last frame has been presented (its host time + the device's output latency).
    let endUnix = unixTime(ofHostTime: pr.endHost) + latency
    let wait = endUnix - nowUnix()
    if wait > 0 { Thread.sleep(forTimeInterval: min(wait, 1)) }
    return ["device": dev.name, "device_uid": dev.uid, "file": url.path, "duration_s": duration, "file_rate": fileRate,
            "device_rate": devRate, "file_channels": Int(file.processingFormat.channelCount),
            // Presentation time of the first frame (device IO time + output latency), the reference capture uses.
            "started_unix": unixTime(ofHostTime: pr.firstHost) + latency, "ended_unix": endUnix,
            "output_latency_ms": latency * 1000]
}
