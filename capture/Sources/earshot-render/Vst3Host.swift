// VST3 side of earshot-render (spec v0.4 section 4, phase 6b; VST3 host support): same jobs and the same result record
// as the AU and CLAP paths.
//   earshot-render info   --vst3 <bundle.vst3> [--plugin-id <class name|class id hex|#index>]
//   earshot-render render --vst3 <bundle.vst3> [--plugin-id ...] --rate R --channels C --jobs jobs.json
// The bundle is loaded by path (CFBundle + GetPluginFactory): no scan, no install, no editor. A FRESH instance per job.
// Values are NORMALIZED (0..1), VST3's own parameter representation; info lists each parameter's plain value too.
// "params" are set on the edit controller and sent to the processor as parameter changes in a zero-sample process
// call (the VST3 parameter flush) before the first audio block, then repeated at sample 0 of block 1 (a plugin that
// ignores the flush still starts from them). Events: scheduled = a point at its exact sample offset; host_step = at
// offset 0 of the block containing the sample. A ramp > 0 is refused (not approximated), as on the CLAP path.

import CVst3Host
import Foundation

struct Vst3Plugin {
    let lib: OpaquePointer
    let name: String
    let index: Int
}

func vst3Desc(_ lib: OpaquePointer, _ i: Int, _ field: Int32) -> String {
    var buf = [CChar](repeating: 0, count: 512)
    return String(cString: ev3_class_desc(lib, Int32(i), field, &buf, Int32(buf.count)))
}

func vst3Fail(_ msg: String) -> NSError {
    NSError(domain: "earshot-render", code: 4, userInfo: [NSLocalizedDescriptionKey: msg])
}

func vst3Open(bundle: String, selector: String?) throws -> Vst3Plugin {
    var err = [CChar](repeating: 0, count: 512)
    guard let lib = ev3_open(bundle, &err, Int32(err.count)) else { throw vst3Fail("vst3 open: \(String(cString: err))") }
    let n = Int(ev3_class_count(lib))
    let names = (0..<n).map { vst3Desc(lib, $0, 1) }
    let cids = (0..<n).map { vst3Desc(lib, $0, 0) }
    var idx = n > 0 ? 0 : -1
    if let s = selector, !s.isEmpty {
        if s.hasPrefix("#"), let i = Int(s.dropFirst()) { idx = i }
        else { idx = names.firstIndex(of: s) ?? cids.firstIndex(of: s.uppercased()) ?? -1 }
    }
    guard idx >= 0, idx < n else {
        throw vst3Fail("no VST3 audio class '\(selector ?? "")' in \(bundle); classes: \(names)")
    }
    return Vst3Plugin(lib: lib, name: names[idx], index: idx)
}

func vst3Create(_ p: Vst3Plugin) throws -> OpaquePointer {
    var err = [CChar](repeating: 0, count: 512)
    guard let inst = ev3_create(p.lib, Int32(p.index), &err, Int32(err.count)) else {
        throw vst3Fail("vst3 create: \(String(cString: err))")
    }
    return inst
}

struct Vst3Param {
    let id: UInt32
    let title: String
    let units: String
    let def: Double
    let steps: Int32
    let flags: Int32
}

func vst3Params(_ inst: OpaquePointer) -> [Vst3Param] {
    (0..<Int(ev3_param_count(inst))).compactMap { i in
        var id: UInt32 = 0, steps: Int32 = 0, flags: Int32 = 0
        var def = 0.0
        var title = [CChar](repeating: 0, count: 512), units = [CChar](repeating: 0, count: 512)
        guard ev3_param_info(inst, Int32(i), &id, &title, 512, &units, 512, &def, &steps, &flags) else { return nil }
        return Vst3Param(id: id, title: String(cString: title), units: String(cString: units), def: def, steps: steps,
                         flags: flags)
    }
}

/// "<id>" (decimal) or the parameter title.
func vst3FindParam(_ params: [Vst3Param], _ key: String) -> Vst3Param? {
    if let v = UInt32(key) { return params.first { $0.id == v } }
    return params.first { $0.title == key }
}

func vst3Tail(_ t: UInt32, _ rate: Double) -> Any { t == UInt32.max ? "infinite" : Double(t) / rate }

func vst3Describe(_ p: Vst3Plugin, rate: Double = 48000) throws -> [String: Any] {
    let inst = try vst3Create(p)
    defer { ev3_destroy(inst) }
    let params: [[String: Any]] = vst3Params(inst).map { q in
        var n = 0.0, plain = 0.0
        let ok = ev3_param_value(inst, q.id, &n, &plain)
        return ["address": q.id, "identifier": q.title, "name": q.title, "min": 0.0, "max": 1.0,
                "default": q.def, "value": ok ? n : NSNull(), "plain_value": ok ? plain : NSNull(),
                "unit": q.units.isEmpty ? NSNull() : q.units, "step_count": q.steps, "flags": q.flags]
    }
    let inCh = Int(ev3_main_channels(inst, true)), outCh = Int(ev3_main_channels(inst, false))
    var out: [String: Any] = [
        "format": "vst3", "plugin_id": vst3Desc(p.lib, p.index, 0), "plugin_index": p.index,
        "name": p.name, "manufacturer": vst3Desc(p.lib, p.index, 2), "component_version": vst3Desc(p.lib, p.index, 3),
        "sub_categories": vst3Desc(p.lib, p.index, 4), "plugin_sdk_version": vst3Desc(p.lib, p.index, 5),
        "host_sdk_version": String(cString: ev3_sdk_version()),
        "plugins_in_bundle": (0..<Int(ev3_class_count(p.lib))).map { vst3Desc(p.lib, $0, 1) },
        "main_input_channels": inCh, "main_output_channels": outCh,
        "parameter_values": "normalized 0..1 (VST3 native); plain_value = normalizedParamToPlain", "parameters": params]
    // latency and tail are read after activation, like a host does: at `rate` with the main output's channel count
    var err = [CChar](repeating: 0, count: 512)
    if outCh == 1 || outCh == 2, ev3_activate(inst, rate, 4096, Int32(outCh), &err, Int32(err.count)) {
        out["latency_s"] = Double(ev3_latency(inst)) / rate
        out["tail_s"] = vst3Tail(ev3_tail(inst), rate)
        out["latency_tail_rate"] = rate
    } else {
        out["latency_s"] = NSNull()
        out["activate_refused"] = outCh == 1 || outCh == 2 ? String(cString: err) : "main output has \(outCh) channels"
    }
    return out
}

func vst3RenderJob(_ p: Vst3Plugin, rate: Double, channels: Int, job: [String: Any]) throws -> [String: Any] {
    let frames = job["frames"] as! Int
    let input = try readPlanar(job["in"] as! String, channels: channels, frames: frames)
    let inst = try vst3Create(p)
    defer { ev3_destroy(inst) }
    let params = vst3Params(inst)
    let whole = job["whole"] as? Bool ?? false
    var blocks: [Int] = (job["blocks"] as? [Int]) ?? [(job["block"] as? Int) ?? 512]
    if whole { blocks = [frames] }
    let maxBlock = blocks.max()!

    var initial: [ev3_event] = []
    var setKeys: [(String, UInt32)] = []
    for (k, v) in (job["params"] as? [String: Double]) ?? [:] {
        guard let q = vst3FindParam(params, k) else { return ["ok": false, "error": "no parameter '\(k)'"] }
        guard (0...1).contains(v) else { return ["ok": false, "error": "parameter '\(k)' = \(v): VST3 values are normalized 0..1"] }
        ev3_param_set(inst, q.id, v)
        initial.append(ev3_event(offset: 0, param_id: q.id, value: v))
        setKeys.append((k, q.id))
    }
    struct Ev { let sample: Int; let id: UInt32; let value: Double; let step: Bool }
    var events: [Ev] = []
    for e in (job["events"] as? [[String: Any]]) ?? [] {
        guard let q = vst3FindParam(params, "\(e["param"]!)") else { return ["ok": false, "error": "no parameter '\(e["param"]!)'"] }
        if (e["ramp"] as? Int ?? 0) > 0 {
            return ["ok": false, "unsupported": "ramp: this VST3 host sends parameter points, not ramps (send a ramp as steps)"]
        }
        let v = e["value"] as! Double
        guard (0...1).contains(v) else { return ["ok": false, "error": "event value \(v): VST3 values are normalized 0..1"] }
        events.append(Ev(sample: e["sample"] as! Int, id: q.id, value: v, step: (e["mode"] as? String) == "host_step"))
    }
    events.sort { $0.sample < $1.sample }

    var err = [CChar](repeating: 0, count: 512)
    guard ev3_activate(inst, rate, Int32(maxBlock), Int32(channels), &err, Int32(err.count)) else {
        return ["ok": false, "unsupported": String(cString: err)]
    }
    var delivery = "none"
    if !initial.isEmpty {
        let st = ev3_process(inst, nil, nil, 0, 0, initial, Int32(initial.count))
        delivery = st == 0 ? "process(numSamples=0) flush before audio, repeated at sample 0 of block 1"
                           : "flush refused (tresult \(st)); parameter changes at sample 0 of block 1"
    }
    let latencyBefore = ev3_latency(inst)

    let inBufs = (0..<channels).map { _ in UnsafeMutablePointer<Float>.allocate(capacity: maxBlock) }
    let outBufs = (0..<channels).map { _ in UnsafeMutablePointer<Float>.allocate(capacity: maxBlock) }
    defer { (inBufs + outBufs).forEach { $0.deallocate() } }
    var inPtrs: [UnsafeMutablePointer<Float>?] = inBufs
    var outPtrs: [UnsafeMutablePointer<Float>?] = outBufs
    var output = [[Float]](repeating: [Float](repeating: 0, count: frames), count: channels)
    var pos = 0, bi = 0, nextEvent = 0
    var pending = initial
    let t0 = Date()
    while pos < frames {
        let n = min(blocks[bi % blocks.count], frames - pos)
        bi += 1
        var evs = pending
        pending = []
        while nextEvent < events.count, events[nextEvent].sample < pos + n {
            let e = events[nextEvent]
            nextEvent += 1
            evs.append(ev3_event(offset: e.step ? 0 : Int32(max(0, e.sample - pos)), param_id: e.id, value: e.value))
        }
        evs.sort { $0.offset < $1.offset }
        for c in 0..<channels {
            input[c].withUnsafeBufferPointer { inBufs[c].update(from: $0.baseAddress!.advanced(by: pos), count: n) }
            outBufs[c].update(repeating: 0, count: n)
        }
        let st = inPtrs.withUnsafeMutableBufferPointer { ip in
            outPtrs.withUnsafeMutableBufferPointer { op in
                ev3_process(inst, ip.baseAddress, op.baseAddress, Int32(n), Int64(pos), evs, Int32(evs.count))
            }
        }
        if st != 0 { return ["ok": false, "error": "process returned tresult \(st) at frame \(pos) (block \(n))"] }
        for c in 0..<channels {
            output[c].withUnsafeMutableBufferPointer { $0.baseAddress!.advanced(by: pos).update(from: outBufs[c], count: n) }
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
    var setParams: [String: Any] = [:]
    for (k, id) in setKeys {
        var v = 0.0, plain = 0.0
        setParams[k] = ev3_param_value(inst, id, &v, &plain) ? v : NSNull()
    }
    return ["ok": true, "frames": frames, "blocks_rendered": bi, "max_block": maxBlock,
            "maximum_frames_to_render": maxBlock,
            "latency_s": Double(ev3_latency(inst)) / rate, "latency_s_before_render": Double(latencyBefore) / rate,
            "tail_s": vst3Tail(ev3_tail(inst), rate),
            "params_set": setParams, "params_delivery": delivery, "restart_flags": ev3_restart_flags(inst),
            "nan": nan, "inf": inf, "denormal": denorm, "render_wall_s": wall, "format": "vst3",
            "plugin_id": vst3Desc(p.lib, p.index, 0), "plugin_name": p.name]
}
