// earshot-render: offline Audio Unit and CLAP render helper (spec v0.4 section 4). Separate from the capture daemon.
// CLAP (--clap <bundle.clap> instead of --component): ClapHost.swift, same commands, jobs and result record.
// VST3 (--vst3 <bundle.vst3>): Vst3Host.swift + CVst3Host (official Steinberg SDK, kept outside the repo tree).
//
//   earshot-render info   --component type:subtype:manu [--canaries]
//   earshot-render render --component type:subtype:manu --rate R --channels C --jobs jobs.json [--canaries]
//
// jobs.json: [{"in": f32 planar file, "out": f32 planar file, "frames": N, "block": n | "blocks": [n...] | "whole": true,
//             "params": {"<address|identifier>": value}, "events": [{"sample", "param", "value", "ramp", "mode"}]}]
// One process per (plugin, rate); a FRESH instance per job. AUAudioUnit.renderBlock is called directly with
// renderingOffline = true (no AVAudioEngine). Native float, no dither, no normalise; the stream is never altered.
// --canaries registers earshot's test AUs IN THIS PROCESS ONLY (AUAudioUnit.registerSubclass): nothing is installed.
// Never scans components, never runs auval, never opens an editor. Prints one JSON object on stdout.

import AVFoundation
import AudioToolbox
import Foundation

let args = CommandLine.arguments
func arg(_ name: String) -> String? {
    guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
    return args[i + 1]
}

func emit(_ obj: [String: Any]) -> Never {
    let data = try! JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys])
    FileHandle.standardOutput.write(data)
    FileHandle.standardOutput.write("\n".data(using: .utf8)!)
    exit(obj["ok"] as? Bool == false ? 1 : 0)
}

func fourCC(_ s: String) -> OSType {
    var v: OSType = 0
    for c in s.utf8.prefix(4) { v = (v << 8) | OSType(c) }
    return v
}

func fourStr(_ v: OSType) -> String {
    String(bytes: [24, 16, 8, 0].map { UInt8((v >> $0) & 0xff) }, encoding: .macOSRoman) ?? "????"
}

func parseComponent(_ s: String) -> AudioComponentDescription? {
    let p = s.split(separator: ":").map(String.init)
    guard p.count == 3, p.allSatisfy({ $0.utf8.count == 4 }) else { return nil }
    return AudioComponentDescription(componentType: fourCC(p[0]), componentSubType: fourCC(p[1]),
                                     componentManufacturer: fourCC(p[2]), componentFlags: 0, componentFlagsMask: 0)
}

/// Async instantiate while pumping the main run loop (many plugins need main-thread init).
func instantiate(_ desc: AudioComponentDescription, timeout: Double = 30) throws -> AUAudioUnit {
    var unit: AUAudioUnit?
    var err: Error?
    var done = false
    AUAudioUnit.instantiate(with: desc, options: []) { u, e in unit = u; err = e; done = true }
    let deadline = Date().addingTimeInterval(timeout)
    while !done && Date() < deadline { RunLoop.main.run(until: Date().addingTimeInterval(0.01)) }
    if let u = unit { return u }
    throw NSError(domain: "earshot-render", code: 1,
                  userInfo: [NSLocalizedDescriptionKey: done ? "instantiate failed: \(err.map { "\($0)" } ?? "no unit")"
                                                              : "instantiate timed out after \(timeout) s"])
}

func findParam(_ au: AUAudioUnit, _ key: String) -> AUParameter? {
    guard let tree = au.parameterTree else { return nil }
    if let a = UInt64(key) { return tree.parameter(withAddress: a) }
    return tree.allParameters.first { $0.identifier == key || $0.keyPath == key }
}

func describe(_ au: AUAudioUnit, _ desc: AudioComponentDescription) -> [String: Any] {
    var flags: UInt32 = 0
    var name = au.audioUnitName ?? "?"
    if let comp = AudioComponentFindNext(nil, [desc]) {
        var d = AudioComponentDescription()
        AudioComponentGetDescription(comp, &d)
        flags = d.componentFlags
        var cf: Unmanaged<CFString>?
        if AudioComponentCopyName(comp, &cf) == noErr, let n = cf?.takeRetainedValue() { name = n as String }
    }
    let params: [[String: Any]] = (au.parameterTree?.allParameters ?? []).map {
        ["address": $0.address, "identifier": $0.identifier, "name": $0.displayName, "min": $0.minValue,
         "max": $0.maxValue, "value": $0.value, "unit": $0.unitName ?? NSNull()]
    }
    return ["name": name, "manufacturer": au.manufacturerName ?? NSNull(), "component_version": au.componentVersion,
            "au_version": (flags & AudioComponentFlags.isV3AudioUnit.rawValue) != 0 ? 3 : 2,
            "latency_s": au.latency, "tail_s": au.tailTime, "maximum_frames_to_render": au.maximumFramesToRender,
            "channel_capabilities": au.channelCapabilities?.map { $0.intValue } ?? NSNull(),
            "input_busses": au.inputBusses.count, "output_busses": au.outputBusses.count, "parameters": params]
}

func readPlanar(_ path: String, channels: Int, frames: Int) throws -> [[Float]] {
    let d = try Data(contentsOf: URL(fileURLWithPath: path))
    guard d.count == channels * frames * 4 else {
        throw NSError(domain: "earshot-render", code: 2,
                      userInfo: [NSLocalizedDescriptionKey: "input \(path): \(d.count) bytes, expected \(channels * frames * 4)"])
    }
    return d.withUnsafeBytes { raw in
        let f = raw.bindMemory(to: Float.self)
        return (0..<channels).map { c in Array(f[(c * frames)..<((c + 1) * frames)]) }
    }
}

/// Render one job on a fresh instance. Returns the record; a plugin refusal is a result, not a crash.
func renderJob(_ desc: AudioComponentDescription, rate: Double, channels: Int, job: [String: Any]) throws -> [String: Any] {
    let frames = job["frames"] as! Int
    let input = try readPlanar(job["in"] as! String, channels: channels, frames: frames)
    let au = try instantiate(desc)
    guard let fmt = AVAudioFormat(standardFormatWithSampleRate: rate, channels: AVAudioChannelCount(channels)) else {
        return ["ok": false, "unsupported": "format"]
    }
    do {
        if au.inputBusses.count > 0 {
            try au.inputBusses[0].setFormat(fmt)
            au.inputBusses[0].isEnabled = true
        }
        try au.outputBusses[0].setFormat(fmt)
    } catch {
        return ["ok": false, "unsupported": "rate/channels refused: \(error)"]
    }
    let whole = job["whole"] as? Bool ?? false
    var blocks: [Int] = (job["blocks"] as? [Int]) ?? [(job["block"] as? Int) ?? 512]
    if whole { blocks = [frames] }
    let maxBlock = blocks.max()!
    au.maximumFramesToRender = AUAudioFrameCount(maxBlock)
    if Int(au.maximumFramesToRender) < maxBlock {
        return ["ok": false, "unsupported": "maximumFramesToRender \(maxBlock) refused (got \(au.maximumFramesToRender))"]
    }
    au.isRenderingOffline = true
    var setParams: [String: Any] = [:]
    for (k, v) in (job["params"] as? [String: Double]) ?? [:] {  // state set before allocate (some AUs need it)
        guard let p = findParam(au, k) else { return ["ok": false, "error": "no parameter '\(k)'"] }
        p.value = AUValue(v)
        setParams[k] = p.value
    }
    try au.allocateRenderResources()
    defer { au.deallocateRenderResources() }
    for (k, v) in (job["params"] as? [String: Double]) ?? [:] { findParam(au, k)!.value = AUValue(v) }
    au.reset()
    let latencyBefore = au.latency

    // input pulled from our planar buffers at the current position
    var pos = 0
    let inPtrs = input.map { ch -> UnsafeMutablePointer<Float> in
        let p = UnsafeMutablePointer<Float>.allocate(capacity: max(frames, 1))
        p.initialize(from: ch, count: frames)
        return p
    }
    let scratch = (0..<channels).map { _ in UnsafeMutablePointer<Float>.allocate(capacity: maxBlock) }
    let outBufs = (0..<channels).map { _ in UnsafeMutablePointer<Float>.allocate(capacity: maxBlock) }
    defer { (inPtrs + scratch + outBufs).forEach { $0.deallocate() } }
    var output = [[Float]](repeating: [Float](repeating: 0, count: frames), count: channels)

    let pull: AURenderPullInputBlock = { _, _, n, _, abl in
        let list = UnsafeMutableAudioBufferListPointer(abl)
        for (c, buf) in list.enumerated() where c < channels {
            let dst = buf.mData?.assumingMemoryBound(to: Float.self) ?? scratch[c]
            dst.update(from: inPtrs[c] + pos, count: Int(n))
            list[c].mData = UnsafeMutableRawPointer(dst)
            list[c].mDataByteSize = n * 4
        }
        return noErr
    }
    // automation: scheduled (sample-accurate, AU ramps) or host_step (unramped value set at the block start)
    let events = ((job["events"] as? [[String: Any]]) ?? []).sorted { ($0["sample"] as! Int) < ($1["sample"] as! Int) }
    var nextEvent = 0
    let schedule = au.scheduleParameterBlock
    let render = au.renderBlock
    var bi = 0
    let t0 = Date()
    while pos < frames {
        let n = min(blocks[bi % blocks.count], frames - pos)
        bi += 1
        while nextEvent < events.count, (events[nextEvent]["sample"] as! Int) < pos + n {
            let e = events[nextEvent]
            nextEvent += 1
            guard let p = findParam(au, "\(e["param"]!)") else { return ["ok": false, "error": "no parameter '\(e["param"]!)'"] }
            let v = AUValue(e["value"] as! Double)
            if (e["mode"] as? String) == "host_step" {
                p.value = v
            } else {
                let off = max(0, (e["sample"] as! Int) - pos)
                schedule(AUEventSampleTimeImmediate + AUEventSampleTime(off), AUAudioFrameCount(e["ramp"] as? Int ?? 0),
                         p.address, v)
            }
        }
        var ts = AudioTimeStamp()
        ts.mSampleTime = Double(pos)
        ts.mFlags = .sampleTimeValid
        var flags = AudioUnitRenderActionFlags()
        let abl = AudioBufferList.allocate(maximumBuffers: channels)
        defer { abl.unsafeMutablePointer.deallocate() }
        for c in 0..<channels {
            abl[c] = AudioBuffer(mNumberChannels: 1, mDataByteSize: UInt32(n * 4), mData: UnsafeMutableRawPointer(outBufs[c]))
        }
        let st = render(&flags, &ts, AUAudioFrameCount(n), 0, abl.unsafeMutablePointer, pull)
        if st != noErr { return ["ok": false, "error": "renderBlock status \(st) at frame \(pos) (block \(n))"] }
        for c in 0..<channels {
            let src = abl[c].mData!.assumingMemoryBound(to: Float.self)
            output[c].withUnsafeMutableBufferPointer { $0.baseAddress!.advanced(by: pos).update(from: src, count: n) }
        }
        pos += n
    }
    let wall = Date().timeIntervalSince(t0)
    var nan = 0, inf = 0, denorm = 0
    var data = Data(capacity: channels * frames * 4)
    for ch in output {
        for v in ch {
            if v.isNaN { nan += 1 } else if v.isInfinite { inf += 1 } else if v.isSubnormal { denorm += 1 }
        }
        ch.withUnsafeBufferPointer { data.append(UnsafeBufferPointer(start: $0.baseAddress, count: $0.count)) }
    }
    try data.write(to: URL(fileURLWithPath: job["out"] as! String))
    return ["ok": true, "frames": frames, "blocks_rendered": bi, "max_block": maxBlock,
            "maximum_frames_to_render": au.maximumFramesToRender,
            "latency_s": au.latency, "latency_s_before_render": latencyBefore, "tail_s": au.tailTime,
            "params_set": setParams, "nan": nan, "inf": inf, "denormal": denorm, "render_wall_s": wall,
            "au_version": describe(au, desc)["au_version"]!]
}

// ---- main -------------------------------------------------------------------------------------------------------
guard args.count >= 2 else { emit(["ok": false, "error": "usage: earshot-render info|render --component t:s:m ..."]) }
if args.contains("--canaries") { registerCanaries() }
if let bundle = arg("--clap") {  // CLAP plugin by bundle path (ClapHost.swift)
    do {
        let plug = try clapOpen(bundle: bundle, selector: arg("--plugin-id"))
        switch args[1] {
        case "info":
            emit(["ok": true, "clap": bundle, "plugin_id": plug.id, "info": try clapDescribe(plug)])
        case "render":
            guard let rate = arg("--rate").flatMap(Double.init), let ch = arg("--channels").flatMap(Int.init),
                  let jobsPath = arg("--jobs") else { emit(["ok": false, "error": "--rate --channels --jobs required"]) }
            let jobs = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: jobsPath))) as! [[String: Any]]
            var results: [[String: Any]] = []
            for job in jobs {
                do { results.append(try clapRenderJob(plug, rate: rate, channels: ch, job: job)) }
                catch { results.append(["ok": false, "error": "\(error)"]) }
            }
            emit(["ok": true, "clap": bundle, "plugin_id": plug.id, "rate": rate, "channels": ch, "results": results])
        default:
            emit(["ok": false, "error": "unknown command \(args[1])"])
        }
    } catch {
        emit(["ok": false, "error": "\(error)"])
    }
}
if let bundle = arg("--vst3") {  // VST3 plugin by bundle path (Vst3Host.swift)
    do {
        let plug = try vst3Open(bundle: bundle, selector: arg("--plugin-id"))
        switch args[1] {
        case "info":
            emit(["ok": true, "vst3": bundle, "plugin_name": plug.name, "info": try vst3Describe(plug)])
        case "render":
            guard let rate = arg("--rate").flatMap(Double.init), let ch = arg("--channels").flatMap(Int.init),
                  let jobsPath = arg("--jobs") else { emit(["ok": false, "error": "--rate --channels --jobs required"]) }
            let jobs = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: jobsPath))) as! [[String: Any]]
            var results: [[String: Any]] = []
            for job in jobs {
                do { results.append(try vst3RenderJob(plug, rate: rate, channels: ch, job: job)) }
                catch { results.append(["ok": false, "error": "\(error)"]) }
            }
            emit(["ok": true, "vst3": bundle, "plugin_name": plug.name, "rate": rate, "channels": ch, "results": results])
        default:
            emit(["ok": false, "error": "unknown command \(args[1])"])
        }
    } catch {
        emit(["ok": false, "error": "\(error)"])
    }
}
guard let compStr = arg("--component"), let desc = parseComponent(compStr) else {
    emit(["ok": false, "error": "--component type:subtype:manufacturer (four chars each) required"])
}
do {
    switch args[1] {
    case "info":
        let au = try instantiate(desc)
        emit(["ok": true, "component": compStr, "info": describe(au, desc)])
    case "render":
        guard let rate = arg("--rate").flatMap(Double.init), let ch = arg("--channels").flatMap(Int.init),
              let jobsPath = arg("--jobs") else { emit(["ok": false, "error": "--rate --channels --jobs required"]) }
        let jobs = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: jobsPath))) as! [[String: Any]]
        var results: [[String: Any]] = []
        for job in jobs {
            do { results.append(try renderJob(desc, rate: rate, channels: ch, job: job)) }
            catch { results.append(["ok": false, "error": "\(error)"]) }
        }
        emit(["ok": true, "component": compStr, "rate": rate, "channels": ch, "results": results])
    default:
        emit(["ok": false, "error": "unknown command \(args[1])"])
    }
} catch {
    emit(["ok": false, "error": "\(error)"])
}
