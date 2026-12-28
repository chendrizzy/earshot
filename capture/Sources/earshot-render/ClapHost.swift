// CLAP side of earshot-render (spec v0.4 section 4, phase 6): same jobs and the same result record as the AU path.
//   earshot-render info   --clap <bundle.clap> [--plugin-id <id|#index>]
//   earshot-render render --clap <bundle.clap> [--plugin-id ...] --rate R --channels C --jobs jobs.json
// The bundle is loaded by path (dlopen of its executable): no scan, no install, no editor. A FRESH instance per job.
// Parameters: "params" are delivered by params.flush before activate (fallback: as events at sample 0 of the first
// block, recorded in params_delivery). Events: scheduled = a CLAP param event at its exact sample; host_step = at the
// start of the block containing the sample. CLAP param events carry no ramp: a ramp > 0 is refused, not approximated.

import CClapHost
import Foundation

struct ClapPlugin {
    let lib: OpaquePointer
    let id: String
    let index: Int
}

func clapErr(_ buf: [CChar]) -> String { String(cString: buf) }

func clapOpen(bundle: String, selector: String?) throws -> ClapPlugin {
    guard let exe = Bundle(path: bundle)?.executablePath else {
        throw NSError(domain: "earshot-render", code: 3, userInfo: [NSLocalizedDescriptionKey: "\(bundle): not a bundle with an executable"])
    }
    var err = [CChar](repeating: 0, count: 512)
    guard let lib = ec_open(exe, bundle, &err, Int32(err.count)) else {
        throw NSError(domain: "earshot-render", code: 3, userInfo: [NSLocalizedDescriptionKey: "clap open: \(clapErr(err))"])
    }
    let n = Int(ec_plugin_count(lib))
    let ids = (0..<n).map { String(cString: ec_plugin_desc(lib, Int32($0), 0)) }
    var idx = 0
    if let s = selector, !s.isEmpty {
        if s.hasPrefix("#"), let i = Int(s.dropFirst()) { idx = i } else if let i = ids.firstIndex(of: s) { idx = i } else { idx = -1 }
    }
    guard idx >= 0, idx < n else {
        throw NSError(domain: "earshot-render", code: 3,
                      userInfo: [NSLocalizedDescriptionKey: "no CLAP plugin '\(selector ?? "")' in \(bundle); ids: \(ids)"])
    }
    return ClapPlugin(lib: lib, id: ids[idx], index: idx)
}

func clapCreate(_ p: ClapPlugin) throws -> OpaquePointer {
    var err = [CChar](repeating: 0, count: 512)
    guard let inst = ec_create(p.lib, p.id, &err, Int32(err.count)) else {
        throw NSError(domain: "earshot-render", code: 3, userInfo: [NSLocalizedDescriptionKey: "clap create: \(clapErr(err))"])
    }
    return inst
}

struct ClapParam {
    let id: UInt32
    let name: String
    let module: String
    let min: Double, max: Double, def: Double
    let flags: UInt32
}

func clapParams(_ inst: OpaquePointer) -> [ClapParam] {
    (0..<Int(ec_param_count(inst))).compactMap { i in
        var id: UInt32 = 0, flags: UInt32 = 0
        var mn = 0.0, mx = 0.0, df = 0.0
        var name = [CChar](repeating: 0, count: 256), module = [CChar](repeating: 0, count: 1024)
        guard ec_param_info(inst, Int32(i), &id, &name, 256, &module, 1024, &mn, &mx, &df, &flags) else { return nil }
        return ClapParam(id: id, name: String(cString: name), module: String(cString: module), min: mn, max: mx, def: df,
                         flags: flags)
    }
}

/// "<id>" (decimal), a name, or "module/name".
func clapFindParam(_ params: [ClapParam], _ key: String) -> ClapParam? {
    if let v = UInt32(key) { return params.first { $0.id == v } }
    return params.first { $0.name == key || "\($0.module)/\($0.name)" == key }
}

func clapDescribe(_ p: ClapPlugin, rate: Double = 48000) throws -> [String: Any] {
    let inst = try clapCreate(p)
    defer { ec_destroy(inst) }
    var buf = [CChar](repeating: 0, count: 32)
    let params: [[String: Any]] = clapParams(inst).map { q in
        var v = 0.0
        let ok = ec_param_value(inst, q.id, &v)
        return ["address": q.id, "identifier": q.module.isEmpty ? q.name : "\(q.module)/\(q.name)", "name": q.name,
                "min": q.min, "max": q.max, "default": q.def, "value": ok ? v : NSNull(), "unit": NSNull(), "flags": q.flags]
    }
    let inCh = Int(ec_main_channels(inst, true)), outCh = Int(ec_main_channels(inst, false))
    var out: [String: Any] = [
        "format": "clap", "plugin_id": p.id, "plugin_index": p.index,
        "name": String(cString: ec_plugin_desc(p.lib, Int32(p.index), 1)),
        "manufacturer": ec_plugin_desc(p.lib, Int32(p.index), 2).map { String(cString: $0) } ?? NSNull(),
        "component_version": ec_plugin_desc(p.lib, Int32(p.index), 3).map { String(cString: $0) } ?? NSNull(),
        "clap_version": String(cString: ec_clap_version(p.lib, &buf, 32)),
        "plugins_in_bundle": (0..<Int(ec_plugin_count(p.lib))).map { String(cString: ec_plugin_desc(p.lib, Int32($0), 0)) },
        "main_input_channels": inCh, "main_output_channels": outCh, "parameters": params]
    // latency is only valid while active: activate at `rate` with the main output's channel count
    var err = [CChar](repeating: 0, count: 512)
    if outCh > 0, ec_activate(inst, rate, 4096, Int32(outCh), &err, Int32(err.count)) {
        let lat = ec_latency(inst), tail = ec_tail(inst)
        out["latency_s"] = lat >= 0 ? Double(lat) / rate : NSNull()
        out["tail_s"] = tail < 0 ? NSNull() : tail >= Int64(Int32.max) ? "infinite" : Double(tail) / rate
        out["latency_tail_rate"] = rate
    } else {
        out["latency_s"] = NSNull()
        out["activate_refused"] = clapErr(err)
    }
    return out
}

func clapRenderJob(_ p: ClapPlugin, rate: Double, channels: Int, job: [String: Any]) throws -> [String: Any] {
    let frames = job["frames"] as! Int
    let input = try readPlanar(job["in"] as! String, channels: channels, frames: frames)
    let inst = try clapCreate(p)
    defer { ec_destroy(inst) }
    let params = clapParams(inst)
    let whole = job["whole"] as? Bool ?? false
    var blocks: [Int] = (job["blocks"] as? [Int]) ?? [(job["block"] as? Int) ?? 512]
    if whole { blocks = [frames] }
    let maxBlock = blocks.max()!

    var initial: [ec_event] = []
    var setKeys: [(String, UInt32)] = []
    for (k, v) in (job["params"] as? [String: Double]) ?? [:] {
        guard let q = clapFindParam(params, k) else { return ["ok": false, "error": "no parameter '\(k)'"] }
        initial.append(ec_event(time: 0, param_id: q.id, value: v))
        setKeys.append((k, q.id))
    }
    var delivery = "none"
    if !initial.isEmpty {
        delivery = ec_flush(inst, initial, Int32(initial.count)) ? "params.flush before activate" : "events at sample 0 of block 1"
    }
    var err = [CChar](repeating: 0, count: 512)
    guard ec_activate(inst, rate, UInt32(maxBlock), Int32(channels), &err, Int32(err.count)) else {
        return ["ok": false, "unsupported": clapErr(err)]
    }
    ec_reset(inst)
    let latencyBefore = ec_latency(inst)

    struct Ev { let sample: Int; let id: UInt32; let value: Double; let step: Bool }
    var events: [Ev] = []
    for e in (job["events"] as? [[String: Any]]) ?? [] {
        guard let q = clapFindParam(params, "\(e["param"]!)") else { return ["ok": false, "error": "no parameter '\(e["param"]!)'"] }
        if (e["ramp"] as? Int ?? 0) > 0 {
            return ["ok": false, "unsupported": "ramp: CLAP parameter events carry no ramp (send a scheduled ramp as steps)"]
        }
        events.append(Ev(sample: e["sample"] as! Int, id: q.id, value: e["value"] as! Double,
                         step: (e["mode"] as? String) == "host_step"))
    }
    events.sort { $0.sample < $1.sample }

    let inBufs = (0..<channels).map { _ in UnsafeMutablePointer<Float>.allocate(capacity: maxBlock) }
    let outBufs = (0..<channels).map { _ in UnsafeMutablePointer<Float>.allocate(capacity: maxBlock) }
    defer { (inBufs + outBufs).forEach { $0.deallocate() } }
    var inPtrs: [UnsafeMutablePointer<Float>?] = inBufs
    var outPtrs: [UnsafeMutablePointer<Float>?] = outBufs
    var output = [[Float]](repeating: [Float](repeating: 0, count: frames), count: channels)
    var pos = 0, bi = 0, nextEvent = 0
    var pending = delivery.hasPrefix("events") ? initial : []
    var statuses: [Int32: Int] = [:]
    let t0 = Date()
    while pos < frames {
        let n = min(blocks[bi % blocks.count], frames - pos)
        bi += 1
        var evs = pending
        pending = []
        while nextEvent < events.count, events[nextEvent].sample < pos + n {
            let e = events[nextEvent]
            nextEvent += 1
            evs.append(ec_event(time: e.step ? 0 : UInt32(max(0, e.sample - pos)), param_id: e.id, value: e.value))
        }
        evs.sort { $0.time < $1.time }
        for c in 0..<channels {
            input[c].withUnsafeBufferPointer { inBufs[c].update(from: $0.baseAddress!.advanced(by: pos), count: n) }
            outBufs[c].update(repeating: 0, count: n)
        }
        let st = inPtrs.withUnsafeMutableBufferPointer { ip in
            outPtrs.withUnsafeMutableBufferPointer { op in
                ec_process(inst, ip.baseAddress, op.baseAddress, UInt32(n), Int64(pos), evs, Int32(evs.count))
            }
        }
        if st == 0 { return ["ok": false, "error": "process returned CLAP_PROCESS_ERROR at frame \(pos) (block \(n))"] }
        statuses[st, default: 0] += 1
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
        var v = 0.0
        setParams[k] = ec_param_value(inst, id, &v) ? v : NSNull()
    }
    let lat = ec_latency(inst), tail = ec_tail(inst)
    let names = [1: "continue", 2: "continue_if_not_quiet", 3: "tail", 4: "sleep"]
    return ["ok": true, "frames": frames, "blocks_rendered": bi, "max_block": maxBlock,
            "maximum_frames_to_render": maxBlock,
            // a plugin without the latency extension reports none: read as 0 (CLAP: no extension = no latency)
            "latency_s": Double(max(lat, 0)) / rate, "latency_s_before_render": Double(max(latencyBefore, 0)) / rate,
            "latency_extension": lat >= 0,
            "tail_s": tail < 0 ? NSNull() : tail >= Int64(Int32.max) ? "infinite" : Double(tail) / rate,
            "params_set": setParams, "params_delivery": delivery,
            "process_status": Dictionary(uniqueKeysWithValues: statuses.map { (names[Int($0.key)] ?? "\($0.key)", $0.value) }),
            "host_requests": ec_requests(inst),
            "nan": nan, "inf": inf, "denormal": denorm, "render_wall_s": wall, "format": "clap", "plugin_id": p.id]
}
