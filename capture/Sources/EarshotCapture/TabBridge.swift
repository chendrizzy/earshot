// WebSocket bridge to the earshot browser extension: tab list, start/stop/route commands, binary PCM frames.
import Foundation
import Network

/// Extension ids built into the allowlist (the id derived from the manifest `key`).
/// Must match extension/ID. $EARSHOT_EXTENSION_IDS adds more at runtime.
public let builtInExtensionIDs: [String] = ["klhgjkjnomhfihhfamfceanjhobkgcgl"]

public let audioFrameMagic: UInt32 = 0x4541_5231
public let audioFrameHeaderBytes = 28

public struct AudioFrameHeader: Equatable {
    public let stream: Int
    public let rate: Double
    public let channels: Int
    public let frames: Int
    public let firstFrameUnix: Double  // seconds
}

/// Validate one binary frame: magic, reserved 0, sane rate/channels/frames, exact byte length, finite time.
public func parseAudioFrame(_ d: Data) -> AudioFrameHeader? {
    guard d.count >= audioFrameHeaderBytes else { return nil }
    return d.withUnsafeBytes { (b: UnsafeRawBufferPointer) -> AudioFrameHeader? in
        let magic = b.loadUnaligned(fromByteOffset: 0, as: UInt32.self).littleEndian
        let stream = b.loadUnaligned(fromByteOffset: 4, as: UInt32.self).littleEndian
        let rate = b.loadUnaligned(fromByteOffset: 8, as: UInt32.self).littleEndian
        let channels = b.loadUnaligned(fromByteOffset: 12, as: UInt16.self).littleEndian
        let reserved = b.loadUnaligned(fromByteOffset: 14, as: UInt16.self).littleEndian
        let frames = b.loadUnaligned(fromByteOffset: 16, as: UInt32.self).littleEndian
        let ms = Double(bitPattern: b.loadUnaligned(fromByteOffset: 20, as: UInt64.self).littleEndian)
        guard magic == audioFrameMagic, reserved == 0, (1...32).contains(channels), frames > 0, frames <= 1 << 20,
              (8000...384_000).contains(rate), ms.isFinite, ms > 0,
              d.count == audioFrameHeaderBytes + 4 * Int(frames) * Int(channels) else { return nil }
        return AudioFrameHeader(stream: Int(stream), rate: Double(rate), channels: Int(channels), frames: Int(frames),
                                firstFrameUnix: ms / 1000)
    }
}

/// Build a binary frame (selftest and tools).
public func encodeAudioFrame(stream: Int, rate: Int, firstFrameUnixMs: Double, planar: [[Float]]) -> Data {
    var d = Data()
    func put<T: FixedWidthInteger>(_ v: T) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
    put(audioFrameMagic); put(UInt32(stream)); put(UInt32(rate)); put(UInt16(planar.count)); put(UInt16(0))
    put(UInt32(planar.first?.count ?? 0)); put(firstFrameUnixMs.bitPattern)
    for ch in planar { for v in ch { put(v.bitPattern) } }
    return d
}

// MARK: - Tab stream

public final class TabStream: CaptureStream {
    public let ring: Ring
    public let kind = "tab"
    public let browser: String
    public let tab: Int
    public let mode: String
    public let mute: Bool
    public let streamNumber: Int
    fileprivate weak var bridge: TabBridge?
    fileprivate var lastError: String?  // guarded by lock: an 'error' the extension sent after a re-attach
    fileprivate var sources: [[String: Any]] = []  // guarded by lock: the extension's 'source' messages (newest last)
    fileprivate var clock: [String: Any]?  // guarded by lock: the newest 'clock' message (page-clock drift)
    private let startedUnix = nowUnix()
    private let lock = NSLock()
    private var running = true
    private var _badFrames = 0
    private var scratch: [Float] = []
    private var helloSeen: [String: Any] = [:]  // guarded by lock

    init(ring: Ring, browser: String, tab: Int, mode: String, mute: Bool, streamNumber: Int, bridge: TabBridge) {
        self.ring = ring; self.browser = browser; self.tab = tab; self.mode = mode; self.mute = mute
        self.streamNumber = streamNumber; self.bridge = bridge
    }

    public var badFrames: Int { lock.withLock { _badFrames } }
    func countBad() { lock.withLock { _badFrames += 1 } }
    var isRunning: Bool { lock.withLock { running } }
    fileprivate func setError(_ e: String?) { lock.withLock { lastError = e } }
    fileprivate func addSource(_ m: [String: Any]) {
        var m = m
        m.removeValue(forKey: "t"); m.removeValue(forKey: "stream")
        lock.withLock { sources.append(m); if sources.count > 32 { sources.removeFirst() } }
    }
    fileprivate func setClock(_ m: [String: Any]) {
        guard let p = (m["drift_ppm"] as? NSNumber)?.doubleValue, p.isFinite else { return }
        let c = (m["correction_ms"] as? NSNumber)?.doubleValue
        lock.withLock { clock = ["clock_drift_ppm": p, "clock_correction_ms": c.flatMap { $0.isFinite ? $0 : nil } ?? NSNull()] }
    }

    /// The newest 'source' message per source id: a latency update is appended, so the history's max is stale.
    static func newestPerSource(_ sources: [[String: Any]]) -> [[String: Any]] {
        var seen = Set<String>(), out: [[String: Any]] = []
        for m in sources.reversed() {
            let k = (m["src"] as? String) ?? (m["src"] as? NSNumber)?.stringValue ?? "?"
            if seen.insert(k).inserted { out.append(m) }
        }
        return out.reversed()
    }

    /// The extension stamps frames with the output timestamp (presentation time) and states the latency it used
    /// per source; latency_ms is the largest of each source's newest one, null until a source has reported one
    /// (unknown, not zero).
    public var captureMeta: [String: Any] {
        let (src, clk) = lock.withLock { (sources, clock) }
        let now = TabStream.newestPerSource(src)
        let lat = now.compactMap { ($0["latency_ms"] as? NSNumber)?.doubleValue }.filter { $0.isFinite }
        let warnings = now.compactMap { $0["warning"] as? String }
        // The browser's own name/version from its hello, kept once seen (a clip read after a disconnect keeps it).
        let live = bridge?.hello(browser) ?? [:]
        let hello = lock.withLock { () -> [String: Any] in if !live.isEmpty { helloSeen = live }; return helloSeen }
        return ["time_reference": "presentation", "latency_ms": lat.max().map { $0 as Any } ?? NSNull(),
                "channels": ring.channels, "downmixed_from": TabStream.downmixedFrom(now, ringChannels: ring.channels).map { $0 as Any } ?? NSNull(),
                "channels_dropped": 0, "tab_sources": src,
                "browser_name": hello["browser"] ?? NSNull(), "browser_version": hello["version"] ?? NSNull(),
                "source_warnings": warnings,
                "clock_drift_ppm": clk?["clock_drift_ppm"] ?? NSNull(), "clock_correction_ms": clk?["clock_correction_ms"] ?? NSNull()]
    }

    /// The widest source the 2-channel tab bus folded (Web Audio's down-mix rules: mixed in, not dropped), from
    /// each 'source' message's channel count; a source left out of the mix (omitted) does not count.
    static func downmixedFrom(_ sources: [[String: Any]], ringChannels: Int) -> Int? {
        let widths = sources.filter { $0["omitted"] == nil }.compactMap { ($0["channels"] as? NSNumber)?.intValue }
        guard let w = widths.max(), w > ringChannels else { return nil }
        return w
    }
    public var browserConnected: Bool { bridge?.isConnected(browser) ?? false }

    /// Single writer: called only on the bridge queue.
    func ingest(_ h: AudioFrameHeader, _ d: Data) {
        // A chunk longer than the ring could only be stored in part: count it, never drop it silently.
        guard h.rate == ring.rate, h.channels == ring.channels, h.frames <= ring.capacity else { countBad(); return }
        let n = h.frames * h.channels
        if scratch.count < n { scratch = [Float](repeating: 0, count: n) }
        scratch.withUnsafeMutableBytes { dst in
            d.withUnsafeBytes { src in
                dst.baseAddress!.copyMemory(from: src.baseAddress! + audioFrameHeaderBytes, byteCount: 4 * n)
            }
        }
        scratch.withUnsafeBufferPointer { p in
            let chans = (0..<h.channels).map { UnsafePointer(p.baseAddress! + $0 * h.frames) }
            ring.writePlanar(chans, frames: h.frames)
        }
        ring.commit(frames: h.frames, sampleTime: nil, unix: h.firstFrameUnix)
    }

    public var stalled: Bool { lock.withLock { isStalled(ring, startedUnix: startedUnix, running: running) } }

    public func stop() {
        let was = lock.withLock { () -> Bool in let r = running; running = false; return r }
        if was { bridge?.stopStream(self) }
    }

    public var sourceJSON: [String: Any] {
        // Tab frames are stamped by the extension with the output timestamp: already presentation time.
        var d: [String: Any] = ["kind": kind, "browser": browser, "tab_id": tab, "mode": mode, "bad_frames": badFrames,
                                "browser_connected": browserConnected, "muted_source": mute]
        d.merge(captureMeta) { a, _ in a }
        if let e = lock.withLock({ lastError }) { d["extension_error"] = e }
        return d
    }
}

// MARK: - Bridge

public final class TabBridge: @unchecked Sendable {
    final class Browser {
        let conn: NWConnection
        var id: String?
        var lastStopSent: [Int: Double] = [:]  // stream number -> when we last told this browser to stop it
        var hello: [String: Any] = [:]
        var tabs: [[String: Any]] = []
        init(_ c: NWConnection) { conn = c }
    }
    final class Pending {
        let sem = DispatchSemaphore(value: 0)
        var reply: [String: Any]?
        var stream: TabStream?
        let ringSeconds: Double, tab: Int, mode: String, browser: String, mute: Bool
        let streamNumber: Int?  // a 'start' request: told to stop if it times out
        init(ringSeconds: Double, tab: Int, mode: String, browser: String, mute: Bool = false, streamNumber: Int? = nil) {
            self.ringSeconds = ringSeconds; self.tab = tab; self.mode = mode; self.browser = browser
            self.mute = mute; self.streamNumber = streamNumber
        }
    }

    public let port: UInt16
    let allowed: Set<String>
    private let queue = DispatchQueue(label: "earshot.tabbridge")
    private let lock = NSLock()
    private var listener: NWListener?
    private var conns: [ObjectIdentifier: Browser] = [:]
    private var nextBrowser = 1
    private var streams: [Int: TabStream] = [:]
    private var pending: [String: Pending] = [:]
    public private(set) var unknownFrames = 0
    public private(set) var listenError: String?
    static let replyTimeout = 5.0
    /// Event sink (the daemon's EventLog): category "tab". Called on the bridge queue, outside `lock`.
    public var onEvent: ((String, [String: Any]) -> Void)?

    public init(port: UInt16, extraIDs: [String]) {
        self.port = port
        allowed = Set(builtInExtensionIDs + extraIDs.map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty })
    }

    func originAllowed(_ origin: String) -> Bool {
        let prefix = "chrome-extension://"
        guard origin.hasPrefix(prefix) else { return false }
        return allowed.contains(String(origin.dropFirst(prefix.count)))
    }

    public func start() {
        let ws = NWProtocolWebSocket.Options()
        ws.autoReplyPing = true
        ws.maximumMessageSize = 8 << 20
        ws.setClientRequestHandler(queue) { [weak self] _, headers in
            let origin = headers.first { $0.name.lowercased() == "origin" }?.value ?? ""
            let ok = self?.originAllowed(origin) ?? false
            if !ok { FileHandle.standardError.write("earshot: rejected WebSocket from origin '\(origin)'\n".data(using: .utf8)!) }
            return NWProtocolWebSocket.Response(status: ok ? .accept : .reject, subprotocol: nil)
        }
        let params = NWParameters.tcp
        params.defaultProtocolStack.applicationProtocols.insert(ws, at: 0)
        params.requiredLocalEndpoint = .hostPort(host: "127.0.0.1", port: NWEndpoint.Port(rawValue: port)!)
        params.allowLocalEndpointReuse = true
        do {
            let l = try NWListener(using: params)
            l.newConnectionHandler = { [weak self] c in self?.accept(c) }
            l.stateUpdateHandler = { [weak self] st in
                if case .failed(let e) = st {
                    self?.lock.withLock { self?.listenError = "\(e)" }
                    FileHandle.standardError.write("earshot: tab bridge listener failed: \(e)\n".data(using: .utf8)!)
                }
            }
            l.start(queue: queue)
            listener = l
        } catch {
            listenError = "\(error)"
        }
    }

    private func accept(_ c: NWConnection) {
        let b = Browser(c)
        lock.withLock { conns[ObjectIdentifier(c)] = b }
        c.stateUpdateHandler = { [weak self] st in
            switch st {
            case .failed, .cancelled: self?.drop(b)
            default: break
            }
        }
        c.start(queue: queue)
        receive(b)
    }

    private func receive(_ b: Browser) {
        b.conn.receiveMessage { [weak self] data, ctx, _, err in
            guard let self else { return }
            if err != nil { b.conn.cancel(); return }
            if let meta = ctx?.protocolMetadata(definition: NWProtocolWebSocket.definition) as? NWProtocolWebSocket.Metadata {
                switch meta.opcode {
                case .text: if let data { self.handleText(b, data) }
                case .binary: if let data { self.handleBinary(b, data) }
                case .close: b.conn.cancel(); return
                default: break
                }
            }
            self.receive(b)
        }
    }

    private func drop(_ b: Browser) {
        let (gone, waiting): (Bool, [Pending]) = lock.withLock {
            let had = conns.removeValue(forKey: ObjectIdentifier(b.conn)) != nil
            // A reconnect with the same browser_id may already be live: its requests are not this socket's.
            guard let id = b.id, browser(id) == nil else { return (false, []) }
            let keys = pending.filter { $0.value.browser == id }.map { $0.key }
            return (had, keys.compactMap { pending.removeValue(forKey: $0) })
        }
        if gone, let id = b.id { onEvent?("browser_disconnected", ["browser": id]) }
        for p in waiting { p.reply = ["t": "error", "error": "browser disconnected"]; p.sem.signal() }
    }

    /// Accept a stable id the extension keeps in chrome.storage.local; old extensions get a per-connection id.
    static func stableBrowserID(_ v: Any?) -> String? {
        guard let s = v as? String, (1...64).contains(s.count),
              s.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_") }) else { return nil }
        return s
    }

    private func handleText(_ b: Browser, _ data: Data) {
        guard let msg = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any], let t = msg["t"] as? String else { return }
        switch t {
        case "hello":
            let (replaced, resume): (Browser?, [TabStream]) = lock.withLock {
                var old: Browser?
                if b.id == nil {
                    if let sid = TabBridge.stableBrowserID(msg["browser_id"]) {
                        old = conns.values.first { $0 !== b && $0.id == sid }
                        old?.id = nil  // the new socket owns this id now; the old one is closed below
                        b.id = sid
                    } else { b.id = "b\(nextBrowser)"; nextBrowser += 1 }
                }
                b.hello = msg
                let id = b.id
                return (old, streams.values.filter { $0.browser == id && $0.isRunning }.sorted { $0.streamNumber < $1.streamNumber })
            }
            replaced?.conn.cancel()
            onEvent?("browser_connected", ["browser": b.id ?? "", "name": msg["browser"] ?? NSNull(), "reattached_streams": resume.count])
            // Re-attach: streams of this browser still leased in the daemon are started again on the new socket.
            for s in resume {
                send(b, ["t": "start", "stream": s.streamNumber, "tab": s.tab, "mode": s.mode, "mute": s.mute, "wall_minus_host_ms": wallMinusHostSeconds() * 1000])
            }
            if !resume.isEmpty { FileHandle.standardError.write("earshot: browser \(b.id ?? "") reconnected, re-attaching \(resume.count) tab stream(s)\n".data(using: .utf8)!) }
        case "tabs":
            let (old, new): ([[String: Any]], [[String: Any]]) = lock.withLock {
                let o = b.tabs; b.tabs = (msg["tabs"] as? [[String: Any]]) ?? []; return (o, b.tabs)
            }
            let ids = { (l: [[String: Any]]) in Set(l.compactMap { $0["id"] as? Int }) }
            let (was, now) = (ids(old), ids(new))
            for t in new { if let i = t["id"] as? Int, !was.contains(i) { onEvent?("tab_appeared", ["source": "tab:\(b.id ?? ""):\(i)", "title": t["title"] ?? ""]) } }
            for i in was.subtracting(now).sorted() { onEvent?("tab_gone", ["source": "tab:\(b.id ?? ""):\(i)"]) }
        case "loss":
            // The extension dropped, moved or resampled audio before sending it: a capture hole at those times.
            guard let n = msg["stream"] as? Int, let from = (msg["from_ms"] as? NSNumber)?.doubleValue,
                  let to = (msg["to_ms"] as? NSNumber)?.doubleValue, from.isFinite, to.isFinite, to >= from,
                  let cause = msg["kind"] as? String, ["late", "early", "reanchor", "rate"].contains(cause) else { return }
            // scope 'source': one page source was left out or late while the mix stayed continuous (it names the
            // source); anything else is a break in the stream itself.
            let src = (msg["source"] as? String).flatMap { $0.count <= 128 ? $0 : nil } ?? (msg["source"] as? NSNumber)?.stringValue
            let scope = (msg["scope"] as? String) == "source" ? "source" : "stream"
            let s: TabStream? = lock.withLock { streams[n].flatMap { $0.browser == b.id ? $0 : nil } }
            let why = scope == "source" ? ((msg["cause"] as? String).flatMap { $0.count <= 64 ? $0 : nil } ?? cause) : cause
            s?.ring.addMark(fromUnix: from / 1000, toUnix: to / 1000, kind: cause == "reanchor" ? "reanchor" : "loss", cause: why,
                            scope: scope, source: scope == "source" ? src : nil)
        case "source":
            // One page source joined the mix: its native rate, path and the latency its stamps include.
            guard let n = msg["stream"] as? Int else { return }
            let s: TabStream? = lock.withLock { streams[n].flatMap { $0.browser == b.id ? $0 : nil } }
            s?.addSource(msg)
            if let s, msg["update"] == nil {  // a latency update is not a join
                var d: [String: Any] = ["stream_id": s.streamNumber, "source": "tab:\(s.browser):\(s.tab)", "src": msg["src"] ?? NSNull(),
                                        "rate": msg["rate"] ?? NSNull(), "channels": msg["channels"] ?? NSNull()]
                if let o = msg["omitted"] { d["omitted"] = o; d["warning"] = msg["warning"] ?? NSNull() }
                onEvent?("tab_source_joined", d)
            }
        case "clock":
            // The extension's measured page-clock drift and the stamp correction it applied (every 10 s).
            guard let n = msg["stream"] as? Int else { return }
            let s: TabStream? = lock.withLock { streams[n].flatMap { $0.browser == b.id ? $0 : nil } }
            s?.setClock(msg)
        case "started", "error", "routed":
            let n = msg["stream"] as? Int
            let key: String? = n.map { "\(b.id ?? "")|s\($0)" } ?? (msg["tab"] as? Int).map { "\(b.id ?? "")|r\($0)" }
            guard let key else { return }
            enum Outcome { case pending(Pending), resumed(TabStream), unknown, none }
            let out: Outcome = lock.withLock {
                if let p = pending[key], p.browser == b.id {
                    pending[key] = nil
                    if t == "started", let n {
                        let rate = (msg["rate"] as? NSNumber)?.doubleValue ?? 0
                        let ch = (msg["channels"] as? Int) ?? 0
                        if (8000...384_000).contains(rate), (1...32).contains(ch) {
                            let s = TabStream(ring: Ring(channels: ch, rate: rate, seconds: p.ringSeconds), browser: p.browser,
                                              tab: p.tab, mode: p.mode, mute: p.mute, streamNumber: n, bridge: self)
                            streams[n] = s
                            p.stream = s
                        }
                    }
                    return .pending(p)
                }
                guard let n else { return .none }
                if let s = streams[n], s.browser == b.id { return .resumed(s) }
                return t == "started" ? .unknown : .none
            }
            switch out {
            case .pending(let p): p.reply = msg; p.sem.signal()
            case .resumed(let s):
                if t == "error" { s.setError((msg["error"] as? String) ?? "error") }
                else if t == "started" {
                    let rate = (msg["rate"] as? NSNumber)?.doubleValue ?? 0, ch = (msg["channels"] as? Int) ?? 0
                    s.setError(rate == s.ring.rate && ch == s.ring.channels ? nil
                               : "re-attached at \(rate) Hz x\(ch), ring is \(s.ring.rate) Hz x\(s.ring.channels): frames count as bad; reopen")
                }
            case .unknown: if let n { sendStop(b, n, force: true) }  // a 'started' nobody waits for (late, or stale)
            case .none: break
            }
        default: break
        }
    }

    /// Tell the extension to stop a stream the daemon does not hold (at most once a second per stream).
    private func sendStop(_ b: Browser, _ n: Int, force: Bool = false) {
        let now = nowUnix()
        let due: Bool = lock.withLock {
            if !force, let t = b.lastStopSent[n], now - t < 1 { return false }
            b.lastStopSent[n] = now
            if b.lastStopSent.count > 256 { b.lastStopSent = b.lastStopSent.filter { now - $0.value < 10 } }
            return true
        }
        if due { send(b, ["t": "stop", "stream": n]) }
    }

    private func handleBinary(_ b: Browser, _ data: Data) {
        let h = parseAudioFrame(data)
        let num = h?.stream ?? (data.count >= 8 ? data.withUnsafeBytes { Int($0.loadUnaligned(fromByteOffset: 4, as: UInt32.self).littleEndian) } : -1)
        let s: TabStream? = lock.withLock {
            guard let s = streams[num], s.browser == b.id else { unknownFrames += 1; return nil }
            return s
        }
        guard let s else {
            if num >= 0 { sendStop(b, num) }  // PCM for a stream the daemon does not hold: it would record forever
            return
        }
        guard let h else { s.countBad(); return }
        s.ingest(h, data)
    }

    private func send(_ b: Browser, _ obj: [String: Any]) {
        let meta = NWProtocolWebSocket.Metadata(opcode: .text)
        let ctx = NWConnection.ContentContext(identifier: "earshot", metadata: [meta])
        b.conn.send(content: jsonString(obj).data(using: .utf8), contentContext: ctx, isComplete: true, completion: .idempotent)
    }

    private func browser(_ id: String) -> Browser? { conns.values.first { $0.id == id } }

    /// The `hello` a connected browser sent (name, version, ext), or empty.
    func hello(_ id: String) -> [String: Any] { lock.withLock { browser(id)?.hello ?? [:] } }

    public func isConnected(_ id: String) -> Bool { lock.withLock { browser(id) != nil } }

    /// Send a command and wait up to 5 s for its reply.
    private func request(_ browserID: String, key: String, _ p: Pending, _ msg: [String: Any]) throws -> Pending {
        let b: Browser = try lock.withLock {
            guard let b = browser(browserID) else { throw CaptureError("no browser '\(browserID)' connected (see `sources` browsers)") }
            if pending[key] != nil { throw CaptureError("a request for \(key) is already waiting") }
            pending[key] = p
            return b
        }
        send(b, msg)
        if p.sem.wait(timeout: .now() + TabBridge.replyTimeout) == .timedOut {
            let late: TabStream? = lock.withLock {
                if pending[key] === p { pending[key] = nil }
                return p.stream
            }
            if let late { late.stop() }
            else if let n = p.streamNumber { send(b, ["t": "stop", "stream": n]) }  // it may still start: stop it now
            throw CaptureError("the extension did not answer '\(msg["t"] ?? "")' within 5 s")
        }
        return p
    }

    public func openTab(browser id: String, tab: Int, streamNumber: Int, mode: String, mute: Bool, ringSeconds: Double) throws -> TabStream {
        let p = Pending(ringSeconds: ringSeconds, tab: tab, mode: mode, browser: id, mute: mute, streamNumber: streamNumber)
        // wall_minus_host_ms: Chromium stamps captured <audio>/<video> audio on the mach host clock; hook.js maps it with this
        let r = try request(id, key: "\(id)|s\(streamNumber)", p, ["t": "start", "stream": streamNumber, "tab": tab, "mode": mode, "mute": mute,
                                                                          "wall_minus_host_ms": wallMinusHostSeconds() * 1000])
        if let s = r.stream { return s }
        let err = (r.reply?["error"] as? String) ?? "the extension sent an invalid 'started' (rate/channels)"
        throw CaptureError("tab \(tab): \(err)")
    }

    /// options: the daemon request; only the route_tab extras are forwarded (gain_pct, pan, keep_device, remember, forget, list, and the
    /// caller's client name, shown in the extension panel as who set the route).
    public func route(browser id: String, tab: Int, deviceLabel: String?, options: [String: Any] = [:]) throws -> [String: Any] {
        let p = Pending(ringSeconds: 0, tab: tab, mode: "", browser: id)
        var msg: [String: Any] = ["t": "route", "tab": tab, "device_label": deviceLabel.map { $0 as Any } ?? NSNull()]
        for k in ["gain_pct", "pan", "keep_device", "remember", "forget", "list", "client"] { if let v = options[k], !(v is NSNull) { msg[k] = v } }
        let r = try request(id, key: "\(id)|r\(tab)", p, msg)
        let reply = r.reply ?? [:]
        if reply["t"] as? String == "error" { throw CaptureError("route tab \(tab): \(reply["error"] ?? "error")") }
        return reply
    }

    fileprivate func stopStream(_ s: TabStream) {
        let b: Browser? = lock.withLock {
            if streams[s.streamNumber] === s { streams[s.streamNumber] = nil }
            return browser(s.browser)
        }
        if let b { send(b, ["t": "stop", "stream": s.streamNumber]) }
    }

    public var browsersJSON: [[String: Any]] {
        lock.withLock {
            conns.values.compactMap { b in
                guard let id = b.id else { return nil }
                return ["id": id, "name": b.hello["browser"] ?? "", "version": b.hello["version"] ?? "",
                        "ext": b.hello["ext"] ?? "", "modes": b.hello["modes"] ?? []]
            }.sorted { ($0["id"] as! String) < ($1["id"] as! String) }
        }
    }

    public var tabsJSON: [[String: Any]] {
        lock.withLock {
            var out: [[String: Any]] = []
            for b in conns.values {
                guard let id = b.id else { continue }
                for t in b.tabs {
                    guard let tid = t["id"] as? Int else { continue }
                    let live = streams.values.first { $0.browser == id && $0.tab == tid }
                    out.append(["source": "tab:\(id):\(tid)", "browser": id, "tab_id": tid,
                                "title": t["title"] ?? "", "url": t["url"] ?? "", "audible": t["audible"] ?? false,
                                "hooked": t["hooked"] ?? false, "capturing": live != nil,
                                "mode": live?.mode ?? NSNull()])
                }
            }
            return out
        }
    }

    public var connectedBrowsers: Int { lock.withLock { conns.values.filter { $0.id != nil }.count } }

    public func shutdown() {
        listener?.cancel()
        lock.withLock { conns.values.forEach { $0.conn.cancel() } }
    }
}
