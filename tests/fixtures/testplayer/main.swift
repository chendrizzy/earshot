// earshot test player: a sine of a given frequency and level, from its own bundle id, so SoundBoard sees it as an
// app source (afplay groups under the terminal; earshot's helper is excluded). Built by build.sh into a scratch .app.
//
//   open -n TestPlayer.app --args --ctl /path/ctl [--freq 997] [--db -200] [--device "BlackHole 16ch"] [--max-s 600]
//
// The control file holds "<freq Hz> <level dBFS>" (or "quit") and is re-read every 20 ms. Level changes ramp over
// 20 ms and frequency changes keep the phase, so the output never jumps. A level of -200 or lower is digital silence
// (the process still runs output, so SoundBoard can tap and route it before it makes sound). Without --device it
// plays to the default output: start it silent and route it first.
import AVFoundation
import CoreAudio
import Foundation

func arg(_ name: String) -> String? {
    let a = CommandLine.arguments
    guard let i = a.firstIndex(of: name), i + 1 < a.count else { return nil }
    return a[i + 1]
}

final class Params: @unchecked Sendable {
    private let lock = NSLock()
    private var _freq: Double
    private var _gain: Double
    init(freq: Double, gain: Double) { _freq = freq; _gain = gain }
    func set(freq: Double, gain: Double) { lock.lock(); _freq = freq; _gain = gain; lock.unlock() }
    func get() -> (Double, Double) {
        // shortcut: a lock in the render callback; fine for a test fixture, never for product audio code.
        lock.lock(); defer { lock.unlock() }
        return (_freq, _gain)
    }
}

func gain(db: Double) -> Double { db <= -200 ? 0 : pow(10, db / 20) }

func deviceID(named name: String) -> AudioDeviceID? {
    var addr = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDevices, mScope: kAudioObjectPropertyScopeGlobal,
                                          mElement: kAudioObjectPropertyElementMain)
    var size: UInt32 = 0
    guard AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size) == noErr else { return nil }
    var ids = [AudioDeviceID](repeating: 0, count: Int(size) / MemoryLayout<AudioDeviceID>.size)
    guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &ids) == noErr else { return nil }
    for id in ids {
        var nameAddr = AudioObjectPropertyAddress(mSelector: kAudioObjectPropertyName, mScope: kAudioObjectPropertyScopeGlobal,
                                                  mElement: kAudioObjectPropertyElementMain)
        var cf: Unmanaged<CFString>?
        var sz = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        if AudioObjectGetPropertyData(id, &nameAddr, 0, nil, &sz, &cf) == noErr, let s = cf?.takeRetainedValue() as String?, s == name {
            return id
        }
    }
    return nil
}

guard let ctl = arg("--ctl") else { FileHandle.standardError.write("need --ctl <file>\n".data(using: .utf8)!); exit(2) }
let maxS = Double(arg("--max-s") ?? "") ?? 600
let params = Params(freq: Double(arg("--freq") ?? "") ?? 997, gain: gain(db: Double(arg("--db") ?? "") ?? -200))

let engine = AVAudioEngine()
if let dev = arg("--device") {
    guard var id = deviceID(named: dev), let au = engine.outputNode.audioUnit else {
        FileHandle.standardError.write("no output device named \(dev)\n".data(using: .utf8)!); exit(3)
    }
    // Refuse to fall back to the default output: a wrong device would be heard.
    guard AudioUnitSetProperty(au, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0, &id,
                               UInt32(MemoryLayout<AudioDeviceID>.size)) == noErr else { exit(4) }
}
let rate = engine.outputNode.outputFormat(forBus: 0).sampleRate
let fmt = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 2)!
var phase = 0.0
var g = 0.0
let rampStep = 1.0 / (0.020 * rate)  // full scale in 20 ms: a ramp, never a jump
let src = AVAudioSourceNode(format: fmt) { _, _, frames, abl in
    let (f, target) = params.get()
    let bufs = UnsafeMutableAudioBufferListPointer(abl)
    let inc = 2 * Double.pi * f / rate
    for n in 0..<Int(frames) {
        if g < target { g = min(target, g + rampStep) } else if g > target { g = max(target, g - rampStep) }
        let v = Float(g * sin(phase))
        phase += inc
        if phase > 2 * Double.pi { phase -= 2 * Double.pi }
        for b in bufs { b.mData!.assumingMemoryBound(to: Float.self)[n] = v }
    }
    return noErr
}
engine.attach(src)
engine.connect(src, to: engine.mainMixerNode, format: fmt)
engine.mainMixerNode.outputVolume = 1
do { try engine.start() } catch { FileHandle.standardError.write("engine: \(error)\n".data(using: .utf8)!); exit(5) }

let started = Date()
Timer.scheduledTimer(withTimeInterval: 0.02, repeats: true) { _ in
    if Date().timeIntervalSince(started) > maxS { exit(0) }
    guard let s = try? String(contentsOfFile: ctl, encoding: .utf8) else { return }
    let p = s.split(whereSeparator: \.isWhitespace)
    if p.first == "quit" { engine.stop(); exit(0) }
    if p.count >= 2, let f = Double(p[0]), let db = Double(p[1]) { params.set(freq: f, gain: gain(db: db)) }
}
signal(SIGTERM) { _ in exit(0) }
RunLoop.main.run()
