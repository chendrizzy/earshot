// earshotd: unix-socket JSON server owning all capture streams (section 3 of the v0.3 spec).
import CoreAudio
import Foundation

public let earshotVersion = "0.4.0"

/// Identity of the binary this process was started from: real path, mtime (ns) and size, read once at start.
/// A client compares it with the file on disk now: a rebuilt helper means this daemon is stale.
public let launchedBinaryID: [String: Any] = {
    var buf = [CChar](repeating: 0, count: Int(PATH_MAX))
    var size = UInt32(buf.count)
    var path = _NSGetExecutablePath(&buf, &size) == 0 ? String(cString: buf) : CommandLine.arguments[0]
    if let r = realpath(path, nil) { path = String(cString: r); free(r) }
    var st = stat()
    guard stat(path, &st) == 0 else { return ["path": path, "mtime_ns": NSNull(), "size": NSNull()] }
    return ["path": path, "mtime_ns": Int64(st.st_mtimespec.tv_sec) * 1_000_000_000 + Int64(st.st_mtimespec.tv_nsec),
            "size": Int64(st.st_size)]
}()

func dbJSON(_ v: Double?) -> Any { v.map { $0 as Any } ?? NSNull() }

/// Shared protocol: what any level reply carries about how the audio was mixed. A level read off a mixdown
/// (or an upmix) is not the source's absolute level.
func levelLabels(_ meta: [String: Any]) -> [String: Any] {
    var d: [String: Any] = ["downmixed_from": meta["downmixed_from"] ?? NSNull(), "channels_dropped": meta["channels_dropped"] ?? NSNull()]  // null = unknown, never 0
    let mixed = !(d["downmixed_from"] is NSNull) || meta["upmixed_from"] != nil
    d["absolute_level_valid"] = !mixed
    for k in ["upmixed_from", "warning_levels", "tap_mode"] { if let v = meta[k] { d[k] = v } }
    return d
}

func log(_ s: String) {
    FileHandle.standardError.write("[earshotd \(String(format: "%.3f", nowUnix()))] \(s)\n".data(using: .utf8)!)
}

public func defaultSocketPath() -> String {
    if let p = ProcessInfo.processInfo.environment["EARSHOT_SOCK"], !p.isEmpty { return p }
    return NSHomeDirectory() + "/Library/Application Support/earshot/earshotd.sock"
}

private func envDouble(_ k: String, _ d: Double) -> Double {
    ProcessInfo.processInfo.environment[k].flatMap(Double.init) ?? d
}

private func num(_ v: Any?) -> Double? { (v as? NSNumber)?.doubleValue }

/// A lease holder. A name ending in ":<pid>" (the Python library's "<prog>:<pid>") is tied to that pid: when it is
/// gone the lease is dropped at the next sweep (a crashed client must not keep a stream, or a muted source, for the
/// whole TTL). Any other name (the CLI's "earshot-cli") lives until close or the TTL.
final class Lease {
    let client: String
    let pid: pid_t?
    var last: Double
    init(_ c: String) {
        client = c; last = nowUnix()
        let tail = c.split(separator: ":").last.map(String.init) ?? ""
        pid = c.contains(":") ? pid_t(tail).flatMap { $0 > 0 ? $0 : nil } : nil
    }
    var ownerGone: Bool {
        guard let pid else { return false }
        return kill(pid, 0) == -1 && errno == ESRCH
    }
}

final class Entry {
    let id: Int
    let key: String
    let source: String
    let mute: Bool
    let stream: CaptureStream
    let openedUnix = nowUnix()
    var leases: [Lease] = []
    var rebuildError: String?
    let rebuildLock = NSLock()       // one rebuild at a time; others skip
    var nextRebuildUnix = 0.0        // backoff: 1 s after a failure, doubling to 30 s
    var rebuildBackoff = 1.0
    var rebuildAttempts = 0
    var rebuildVia: String?          // "reconcile" when the periodic reconcile asked for the pending rebuild
    /// What the sweeper last reported for this stream (event diffs): source_alive, stalled, rebuilds, hole counters.
    var seen: (alive: Bool, stalled: Bool, rebuilds: Int, holes: [String: Int])?
    init(id: Int, key: String, source: String, mute: Bool, stream: CaptureStream) {
        self.id = id; self.key = key; self.source = source; self.mute = mute; self.stream = stream
    }
}

public final class Daemon: @unchecked Sendable {
    let sockPath: String
    let startedUnix = nowUnix()
    let leaseTTL: Double
    let idleExit: Double
    let bridge: TabBridge
    public let events = EventLog()
    private var hal: HALWatcher?
    private let lock = NSLock()
    private var keyLocks: [String: NSLock] = [:]  // one stream creation per source key at a time (guarded by lock)
    private var entries: [Int: Entry] = [:]
    private var nextID = 1
    private var idleSince = nowUnix()
    private var listenFD: Int32 = -1
    /// Periodic process-list reconcile (FineTune's 10 s refresh), run from the 1 s sweeper only while a tap is open.
    let reconcileS: Double
    private let exitRebuild: Bool    // EARSHOT_DEBUG_NO_EXIT_REBUILD=1 turns it off so a test sees the reconcile alone
    private var reconcileTicks = 0   // guarded by lock
    private var nextReconcile = 0.0, lastProcObjs: [AudioObjectID]?  // sweeper thread only

    public init(sockPath: String = defaultSocketPath(), leaseTTL: Double? = nil, idleExit: Double? = nil) {
        self.sockPath = sockPath
        self.leaseTTL = leaseTTL ?? envDouble("EARSHOT_LEASE_TTL_S", 900)
        self.idleExit = idleExit ?? envDouble("EARSHOT_IDLE_EXIT_S", 1800)
        reconcileS = envDouble("EARSHOT_RECONCILE_S", 10)
        let env = ProcessInfo.processInfo.environment
        exitRebuild = env["EARSHOT_DEBUG_NO_EXIT_REBUILD"] != "1"
        let port = env["EARSHOT_TAB_PORT"].flatMap(UInt16.init) ?? 47821
        bridge = TabBridge(port: port, extraIDs: (env["EARSHOT_EXTENSION_IDS"] ?? "").split(separator: ",").map(String.init))
        bridge.onEvent = { [events] type, d in events.add("tab", type, d) }
    }

    // MARK: socket

    private func makeAddr(_ path: String) throws -> sockaddr_un {
        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        let bytes = Array(path.utf8)
        guard bytes.count < MemoryLayout.size(ofValue: addr.sun_path) else {
            throw CaptureError("socket path too long (\(bytes.count) bytes, max 103): \(path)")
        }
        withUnsafeMutableBytes(of: &addr.sun_path) { p in p.copyBytes(from: bytes); p[bytes.count] = 0 }
        return addr
    }

    private func canConnect(_ path: String) -> Bool {
        guard var addr = try? makeAddr(path) else { return false }
        let fd = socket(AF_UNIX, SOCK_STREAM, 0)
        defer { close(fd) }
        return withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { connect(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size)) == 0 }
        }
    }

    /// Runs forever (exits the process on shutdown / idle).
    public func run() throws -> Never {
        signal(SIGPIPE, SIG_IGN)
        let dir = (sockPath as NSString).deletingLastPathComponent
        if !FileManager.default.fileExists(atPath: dir) {
            try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true,
                                                    attributes: [.posixPermissions: 0o700])
        } else if sockPath == NSHomeDirectory() + "/Library/Application Support/earshot/earshotd.sock" {
            chmod(dir, 0o700)
        }
        // The lock lives as long as this process (fd never closed): only the holder may unlink + bind the socket,
        // so two `serve` started at once cannot unlink each other's live socket.
        let lockFD = Darwin.open(sockPath + ".lock", O_CREAT | O_RDWR, 0o600)
        var tries = 0  // a daemon that is shutting down releases it within moments
        // A start-race loser exits as soon as the winner answers: waiting out the 3 s would let it take the
        // lock (and start a daemon nobody asked for) if the winner is shut down in the meantime.
        var locked = lockFD < 0
        while !locked, tries < 60 {
            locked = flock(lockFD, LOCK_EX | LOCK_NB) == 0
            if locked || canConnect(sockPath) { break }
            tries += 1; Thread.sleep(forTimeInterval: 0.05)
        }
        if !locked {
            print(jsonString(["ok": true, "message": "earshotd already running", "socket": sockPath]))
            exit(0)
        }
        if FileManager.default.fileExists(atPath: sockPath) {
            if canConnect(sockPath) {
                print(jsonString(["ok": true, "message": "earshotd already running", "socket": sockPath]))
                exit(0)
            }
            unlink(sockPath)
        }
        var addr = try makeAddr(sockPath)
        listenFD = socket(AF_UNIX, SOCK_STREAM, 0)
        guard listenFD >= 0 else { throw CaptureError("socket() failed: errno \(errno)") }
        let old = umask(0o177)
        let rc = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { bind(listenFD, $0, socklen_t(MemoryLayout<sockaddr_un>.size)) }
        }
        umask(old)
        if rc != 0 {
            if errno == EADDRINUSE, canConnect(sockPath) {
                print(jsonString(["ok": true, "message": "earshotd already running", "socket": sockPath])); exit(0)
            }
            throw CaptureError("bind \(sockPath) failed: errno \(errno)")
        }
        chmod(sockPath, 0o600)
        guard listen(listenFD, 64) == 0 else { throw CaptureError("listen failed: errno \(errno)") }
        bridge.start()
        hal = HALWatcher(log: events)
        log("listening on \(sockPath), tabs on 127.0.0.1:\(bridge.port), lease ttl \(leaseTTL) s, idle exit \(idleExit) s")
        let sweeper = Thread { [unowned self] in while true { Thread.sleep(forTimeInterval: 1); self.sweep() } }
        sweeper.start()
        while true {
            let c = accept(listenFD, nil, nil)
            if c < 0 { if errno == EINTR { continue }; throw CaptureError("accept failed: errno \(errno)") }
            var one: Int32 = 1
            setsockopt(c, SOL_SOCKET, SO_NOSIGPIPE, &one, socklen_t(MemoryLayout<Int32>.size))
            Thread { [unowned self] in self.serve(c) }.start()
        }
    }

    private func serve(_ fd: Int32) {
        defer { close(fd) }
        var buf = Data()
        var chunk = [UInt8](repeating: 0, count: 65536)
        while true {
            let n = read(fd, &chunk, chunk.count)
            if n <= 0 { return }
            buf.append(contentsOf: chunk[0..<n])
            if buf.count > 1 << 20 { _ = writeLine(fd, ["ok": false, "error": "request line too long"]); return }
            while let nl = buf.firstIndex(of: 10) {
                let line = buf[buf.startIndex..<nl]
                buf = Data(buf[(nl + 1)...])
                if line.allSatisfy({ $0 == 32 || $0 == 13 }) { continue }
                var resp: [String: Any]
                var id: Any = NSNull()
                if let req = (try? JSONSerialization.jsonObject(with: line)) as? [String: Any] {
                    id = req["id"] ?? NSNull()
                    do { resp = try handle(req) } catch let e as CaptureError { resp = ["ok": false, "error": e.message] }
                    catch { resp = ["ok": false, "error": "\(error)"] }
                } else {
                    resp = ["ok": false, "error": "request is not a JSON object"]
                }
                resp["id"] = id
                let exitAfter = resp.removeValue(forKey: "_exit") != nil
                _ = writeLine(fd, resp)
                if exitAfter { finish() }
            }
        }
    }

    private func writeLine(_ fd: Int32, _ obj: [String: Any]) -> Bool {
        let bytes = Array((jsonString(obj) + "\n").utf8)
        var off = 0
        while off < bytes.count {
            let w = bytes[off...].withUnsafeBufferPointer { write(fd, $0.baseAddress, $0.count) }
            if w <= 0 { return false }
            off += w
        }
        return true
    }

    private func finish() -> Never {
        let all = lock.withLock { () -> [Entry] in let e = Array(entries.values); entries.removeAll(); return e }
        all.forEach { $0.stream.stop() }
        bridge.shutdown()
        unlink(sockPath)
        log("exit")
        exit(0)
    }

    // MARK: leases / idle

    private func sweep() {
        let now = nowUnix()
        var stopped: [Entry] = []
        let idle: Bool = lock.withLock {
            for e in entries.values {
                e.leases.removeAll { l in
                    if now - l.last > leaseTTL { return true }
                    if l.ownerGone { log("stream \(e.id): lease holder \(l.client) exited, dropping its lease"); return true }
                    return false
                }
                if e.leases.isEmpty { stopped.append(e); entries[e.id] = nil }
            }
            if !entries.isEmpty { idleSince = now }
            return entries.isEmpty && now - idleSince > idleExit
        }
        for e in stopped {
            log("stream \(e.id) (\(e.source)): leases expired, stopping"); e.stream.stop()
            events.add("stream", "stream_closed", ["stream_id": e.id, "source": e.source, "reason": "leases expired or holders exited"])
        }
        if idle { log("idle for \(Int(idleExit)) s with no streams"); finish() }
        // Rebuild here too, not only on access: an app that restarts is picked up within a second (with backoff).
        let all = lock.withLock { Array(entries.values) }
        reconcile(all, now)
        for e in all { maybeRebuild(e); diffState(e) }
    }

    /// Catches process changes the exit check misses (an app relaunched while one of its pids lives, a new helper, a
    /// relaunched app excluded by system-except:). One property read per tick; the sources are re-resolved only when
    /// the process object list changed. No work at all while no tap is open.
    private func reconcile(_ all: [Entry], _ now: Double) {
        let taps = all.filter { $0.stream is TapStream }
        guard reconcileS > 0, !taps.isEmpty else { lastProcObjs = nil; return }
        guard now >= nextReconcile else { return }
        nextReconcile = now + reconcileS
        lock.withLock { reconcileTicks += 1 }
        let objs = (try? readArray(AudioObjectID(kAudioObjectSystemObject), kAudioHardwarePropertyProcessObjectList)) ?? []
        guard objs != lastProcObjs else { return }
        var done = true
        for e in taps where (e.stream as! TapStream).resolvesToNewProcesses {
            log("stream \(e.id) (\(e.source)): reconcile found new processes, rebuilding")
            e.rebuildLock.withLock { e.rebuildVia = "reconcile" }
            if !maybeRebuild(e, force: true) { done = false; e.rebuildLock.withLock { e.rebuildVia = nil } }
        }
        lastProcObjs = done ? objs : nil  // a skipped or failed rebuild is tried again next tick
    }

    /// Stream state changes become events here (1 s sweeper, never the IO path).
    private func diffState(_ e: Entry) {
        let st = e.stream.ring.stats
        let now = (alive: e.stream.sourceAlive, stalled: e.stream.stalled, rebuilds: (e.stream as? TapStream)?.rebuilds ?? 0,
                   holes: ["gap": st.gaps, "splice": st.splices, "reanchor": st.reanchors, "mark": st.marks])
        let was = e.seen ?? now
        e.seen = now
        let base: [String: Any] = ["stream_id": e.id, "source": e.source]
        if now.alive != was.alive { events.add("stream", "source_alive_changed", base.merging(["source_alive": now.alive]) { a, _ in a }) }
        if now.stalled != was.stalled {
            events.add("stream", "stalled_changed", base.merging(["stalled": now.stalled, "reason": st.stallReason ?? NSNull()]) { a, _ in a })
        }
        if now.rebuilds > was.rebuilds {
            var d = base.merging(["rebuilds": now.rebuilds]) { a, _ in a }
            if let via = e.rebuildLock.withLock({ () -> String? in defer { e.rebuildVia = nil }; return e.rebuildVia }) { d["via"] = via }
            events.add("stream", "stream_rebuilt", d)
        }
        // "mark": a loss / format / reanchor mark (the tab bridge's loss reports, a format stall).
        var new: [String: Int] = [:]
        for (k, n) in now.holes where n > (was.holes[k] ?? 0) { new[k] = n - (was.holes[k] ?? 0) }
        if !new.isEmpty { events.add("stream", "capture_hole", base.merging(["new": new, "totals": now.holes]) { a, _ in a }) }
    }

    /// Look up a stream, refresh its leases, and rebuild a stalled tap once per access.
    private func entry(_ req: [String: Any]) throws -> Entry {
        guard let sid = (req["stream_id"] as? NSNumber)?.intValue else { throw CaptureError("stream_id is required") }
        let client = req["client"] as? String
        let e: Entry = try lock.withLock {
            guard let e = entries[sid] else { throw CaptureError("no stream \(sid) (see `streams`)") }
            let now = nowUnix()
            for l in e.leases where client == nil || l.client == client { l.last = now }
            return e
        }
        maybeRebuild(e)
        return e
    }

    /// Rebuild a tap that is stalled, or an app: tap whose processes all exited (re-resolved: picks up a restarted
    /// app). One rebuild at a time per stream; backoff 1 s doubling to 30 s after a failure.
    /// `force`: the reconcile found new processes (backoff and the one-at-a-time lock still apply). Returns whether
    /// the tap is rebuilt (false: not due, skipped or failed).
    @discardableResult
    private func maybeRebuild(_ e: Entry, force: Bool = false) -> Bool {
        if let tap = e.stream as? TapStream, nowUnix() >= e.rebuildLock.withLock({ e.nextRebuildUnix }),
           force || tap.stalled || tap.wantsRebuild || (exitRebuild && tap.followsApp && !tap.sourceAlive), e.rebuildLock.try() {
            defer { e.rebuildLock.unlock() }
            e.rebuildAttempts += 1
            do {
                try tap.rebuild()
                e.rebuildError = nil; e.rebuildBackoff = 1; e.nextRebuildUnix = nowUnix() + 1
                log("stream \(e.id): tap rebuilt")
                return true
            } catch {
                e.rebuildError = "\(error)"
                e.nextRebuildUnix = nowUnix() + e.rebuildBackoff
                e.rebuildBackoff = min(e.rebuildBackoff * 2, 30)
                log("stream \(e.id): rebuild failed (\(error)); next try in \(e.nextRebuildUnix - nowUnix()) s")
                events.add("stream", "rebuild_failed", ["stream_id": e.id, "source": e.source, "error": "\(error)",
                                                        "next_try_s": e.nextRebuildUnix - nowUnix()])
            }
        }
        return false
    }

    /// source_alive and, when the source is gone, a warning saying what the stream now holds.
    private func aliveInfo(_ e: Entry) -> [String: Any] {
        let alive = e.stream.sourceAlive
        var d: [String: Any] = ["source_alive": alive]
        if !alive, let tap = e.stream as? TapStream {
            let pids = tap.processes.map { String($0.pid) }.joined(separator: ",")
            d["warning"] = tap.followsApp
                ? "the app's processes (\(pids)) exited: this stream records silence until the app starts again (re-resolved with backoff)"
                : "tapped process \(pids) exited: this stream now records only silence; close it"
        }
        return d
    }

    // MARK: commands

    func handle(_ req: [String: Any]) throws -> [String: Any] {
        guard let cmd = req["cmd"] as? String else { throw CaptureError("cmd is required") }
        switch cmd {
        case "ping":
            let n = lock.withLock { entries.count }
            return ["ok": true, "version": earshotVersion, "binary_id": launchedBinaryID, "pid": Int(getpid()), "started_unix": startedUnix,
                    "streams": n, "browsers": bridge.connectedBrowsers, "socket": sockPath, "tab_port": Int(bridge.port),
                    "lease_ttl_s": leaseTTL, "tab_bridge_error": bridge.listenError ?? NSNull(),
                    "reconcile": ["interval_s": reconcileS, "ticks": lock.withLock { reconcileTicks }]]
        case "sources": return try sources(req["kind"] as? String)
        case "permissions": return audioCapturePermission().merging(["ok": true]) { a, _ in a }
        case "open": return try open(req)
        case "close": return try closeStream(req)
        case "streams":
            let all = lock.withLock { entries.values.sorted { $0.id < $1.id } }
            return ["ok": true, "streams": all.map(describe)]
        case "snapshot":
            let e = try entry(req)
            _ = try outURL(req)  // argument errors before state errors, as in "record"
            let r = e.stream.ring
            let snap: Snapshot
            let requested: Double
            if let last = num(req["last_s"]) {
                guard last > 0 else { throw CaptureError("last_s must be > 0") }
                requested = last
                guard r.available().total > 0 else { throw CaptureError("stream has no audio yet") }
                snap = r.exportLast(seconds: min(last, r.seconds))
            } else if let a = num(req["from_unix"]), let b = num(req["to_unix"]) {
                guard b > a else { throw CaptureError("to_unix must be after from_unix") }
                guard r.available().total > 0 else { throw CaptureError("stream has no audio yet") }
                requested = b - a
                snap = r.export(fromUnix: a, toUnix: b)
            } else { throw CaptureError("snapshot needs last_s, or from_unix and to_unix") }
            var res = try writeSnap(e, snap, req, ring: r)
            res["requested_s"] = requested
            let want = Int64((requested * r.rate).rounded())
            if Int64(snap.frames) < want - 1 {
                var why = requested > r.seconds ? "the ring holds only \(r.seconds) s (ring_s)"
                    : "the ring does not hold all of that window (not enough audio yet, or it is older than ring_s \(r.seconds) s, or in the future)"
                if let st = r.stats.stallReason { why = "the stream is stalled: \(st)" }
                res["warning_short"] = "returned \(String(format: "%.3f", Double(snap.frames) / r.rate)) s of the \(requested) s requested: \(why)"
            }
            return res
        case "record":
            let e = try entry(req)
            let r = e.stream.ring
            guard let secs = num(req["seconds"]), secs > 0, secs <= 600 else { throw CaptureError("seconds must be in (0, 600]") }
            guard secs <= r.seconds else { throw CaptureError("seconds (\(secs)) > this stream's ring_s (\(r.seconds)); reopen with a larger ring_s") }
            let out = try outURL(req)  // validate before waiting
            // A wall window starting where the newest audio ends now (presentation time), recorded as it arrives.
            let s0 = r.stats
            let t0 = s0.total > 0 ? s0.lastWriteUnix : nowUnix()
            let t1 = t0 + secs
            let deadline = nowUnix() + secs + 5
            // Re-read the ring each time: a provisional tap is rebuilt natively into a new ring when its process plays.
            while e.stream.ring.stats.lastWriteUnix < t1 && nowUnix() < deadline { Thread.sleep(forTimeInterval: 0.02) }
            let rr = e.stream.ring
            let snap = rr.export(fromUnix: t0, toUnix: t1)
            guard snap.frames > 0 else { throw CaptureError("stream delivered no audio in \(Int(secs + 5)) s (stalled: \(e.stream.stalled))") }
            var res = try writeSnap(e, snap, req, out: out, ring: rr)
            let want = Int((secs * rr.rate).rounded())
            if snap.frames < want - 1 { res["warning_short"] = "captured \(snap.frames) of \(want) frames" }
            return res
        case "levels":
            let e = try entry(req)
            let w = num(req["window_s"]) ?? 0.4
            guard w > 0 else { throw CaptureError("window_s must be > 0") }
            let r = e.stream.ring
            let l = r.levels(window: min(w, r.seconds))
            return (["ok": true, "stream_id": e.id, "peak_db": dbJSON(l.peakDB), "rms_db": dbJSON(l.rmsDB), "frames": l.frames] as [String: Any])
                .merging(levelLabels(e.stream.captureMeta)) { a, _ in a }
        case "wait": return try wait(req)
        case "events": return try readEvents(req)
        case "diagnose": return try diagnose(try entry(req), req)
        case "play":
            guard let dev = req["device"] as? String, !dev.isEmpty else { throw CaptureError("device is required") }
            guard let file = req["file"] as? String, file.hasPrefix("/") else { throw CaptureError("file must be an absolute path") }
            var r = try playFile(URL(fileURLWithPath: file), device: dev, allowDefault: (req["allow_default"] as? Bool) ?? false)
            r["ok"] = true
            return r
        case "tab_route":
            guard let tab = req["tab"] as? String, case let (b, t, _)? = parseTab(tab) else {
                throw CaptureError("tab must be a source like tab:<browser id>:<tab id> (see `sources` tabs)")
            }
            let label = req["device_label"] as? String
            var r = try bridge.route(browser: b, tab: t, deviceLabel: label, options: req)
            r["ok"] = true
            r.removeValue(forKey: "t")
            return r
        case "shutdown":
            return ["ok": true, "stopping": lock.withLock { entries.count }, "_exit": true]
        default:
            throw CaptureError("unknown cmd '\(cmd)'")
        }
    }

    private func outURL(_ req: [String: Any]) throws -> URL {
        guard let out = req["out"] as? String, out.hasPrefix("/"), out.lowercased().hasSuffix(".wav") else {
            throw CaptureError("out must be an absolute path ending in .wav")
        }
        return URL(fileURLWithPath: out)
    }

    private func writeSnap(_ e: Entry, _ snap: Snapshot, _ req: [String: Any], out: URL? = nil, ring: Ring? = nil) throws -> [String: Any] {
        let url = try out ?? outURL(req)
        let ring = ring ?? e.stream.ring
        var r = try writeWav(snap, rate: ring.rate, to: url)
        r["ok"] = true
        r["stream_id"] = e.id
        r["source"] = e.source
        r["start_unix"] = snap.startUnix ?? NSNull()
        r["gaps_in_window"] = snap.gapsInWindow
        r["capture_holes"] = snap.holes.map { $0.json }
        r.merge(e.stream.captureMeta) { _, b in b }
        r["channels"] = ring.channels  // the clip's own width (a provisional tap's ring may have been replaced since)
        if let why = ring.stats.stallReason { r["stalled_reason"] = why }
        if let err = e.rebuildLock.withLock({ e.rebuildError }) { r["rebuild_error"] = err }
        r["muted_source"] = e.mute
        r.merge(aliveInfo(e)) { _, b in b }
        return r
    }

    private func wait(_ req: [String: Any]) throws -> [String: Any] {
        let e = try entry(req)
        var r = e.stream.ring
        guard let until = req["until"] as? String, until == "sound" || until == "silence" else {
            throw CaptureError("until must be 'sound' or 'silence'")
        }
        let thr = num(req["threshold_db"]) ?? -50
        let hold = min(max(num(req["hold_s"]) ?? 0.2, 0.01), r.seconds)
        let timeout = min(max(num(req["timeout_s"]) ?? 30, 0), 600)
        let t0 = nowUnix()
        while true {
            r = e.stream.ring  // a provisional tap is rebuilt natively into a new ring when its process plays
            let l = r.levels(window: hold)
            let need = Int(hold * r.rate * 0.9)
            let met = l.frames >= need && r.sustained(window: hold, above: until == "sound", thr: thr).met
            let now = nowUnix()
            if met || now - t0 >= timeout {
                let total = r.available().total
                let at = met ? r.unix(ofFrame: total - Int64(l.frames)) : nil
                return (["ok": true, "stream_id": e.id, "met": met, "at_unix": at ?? NSNull(), "waited_s": now - t0,
                         "level": ["peak_db": dbJSON(l.peakDB), "rms_db": dbJSON(l.rmsDB)]] as [String: Any])
                    .merging(levelLabels(e.stream.captureMeta)) { a, _ in a }
            }
            Thread.sleep(forTimeInterval: 0.05)
        }
    }

    private func describe(_ e: Entry) -> [String: Any] {
        let r = e.stream.ring
        let s = r.stats
        let l = r.levels(window: 0.4)
        var d: [String: Any] = [
            "stream_id": e.id, "source": e.source, "kind": e.stream.kind, "rate": r.rate, "channels": r.channels,
            "ring_s": r.seconds, "buffered_s": Double(r.available().total - r.available().oldest) / r.rate,
            "total_frames": s.total, "gaps": s.gaps, "gap_frames": s.gapFrames, "overlap_frames": s.overlapFrames,
            "splices": s.splices, "reanchors": s.reanchors,
            "last_write_unix": s.anchorFrame >= 0 ? s.lastWriteUnix : NSNull(), "stalled": e.stream.stalled,
            "leases": lock.withLock { e.leases.map { $0.client } }, "level": ["peak_db": dbJSON(l.peakDB), "rms_db": dbJSON(l.rmsDB)],
            "opened_unix": e.openedUnix, "muted_source": e.mute, "detail": e.stream.sourceJSON,
        ]
        d["quiet_frames"] = s.quietFrames
        d.merge(e.stream.captureMeta) { a, _ in a }
        if let why = s.stallReason { d["stalled_reason"] = why }
        if let t = e.stream as? TabStream {
            d["bad_frames"] = t.badFrames
            d["browser_connected"] = t.browserConnected
        }
        if let tap = e.stream as? TapStream { d["rebuilds"] = tap.rebuilds; d["rebuild_attempts"] = e.rebuildLock.withLock { e.rebuildAttempts } }
        if let err = e.rebuildLock.withLock({ e.rebuildError }) { d["rebuild_error"] = err }
        d.merge(aliveInfo(e)) { _, b in b }
        return d
    }

    private func sources(_ kind: String?) throws -> [String: Any] {
        guard kind == nil || ["apps", "devices", "tabs"].contains(kind!) else { throw CaptureError("kind must be apps, devices or tabs") }
        var r: [String: Any] = ["ok": true]
        if kind == nil || kind == "apps" {
            r["apps"] = try listProcesses().filter { $0.pid != getpid() }.map { $0.json }
        }
        if kind == nil || kind == "devices" { r["devices"] = try listDevices().map { $0.json } }
        if kind == nil || kind == "tabs" {
            r["tabs"] = bridge.tabsJSON
            r["browsers"] = bridge.browsersJSON
        }
        return r
    }

    private func parseTab(_ s: String) -> (String, Int, String)? {
        let p = s.split(separator: ":", omittingEmptySubsequences: false)
        guard p.count == 3, p[0] == "tab", !p[1].isEmpty, let t = Int(p[2]) else { return nil }
        return (String(p[1]), t, s)
    }

    private func open(_ req: [String: Any]) throws -> [String: Any] {
        guard let source = req["source"] as? String, !source.isEmpty else { throw CaptureError("source is required") }
        let ringS = num(req["ring_s"]) ?? 30
        guard ringS >= 1, ringS <= 600 else { throw CaptureError("ring_s must be in [1, 600]") }
        let mute = (req["mute"] as? Bool) ?? false
        // Muting `system` silences everything the owner hears: only on an explicit allow.
        if source == "system" || source.hasPrefix("system-except:"), mute, (req["allow_system_mute"] as? Bool) != true {
            throw CaptureError("mute on 'system' silences the whole Mac's output; pass allow_system_mute=true to really do that")
        }
        let client = (req["client"] as? String) ?? "anonymous"
        let mode = (req["mode"] as? String) ?? "hook"

        // Canonical key + how to build the stream.
        var key: String
        let make: (Int) throws -> CaptureStream
        if source == "system" {
            key = "system"
            make = { _ in try TapStream(processes: [], system: true, mute: mute, ringSeconds: ringS) }
        } else if source.hasPrefix("system-except:") {
            // Everything the default output plays except these: comma-separated pids and/or app bundle ids / names,
            // each matched as pid: / app: would be. One exclusive tap (stereoGlobalTapButExcludeProcesses family).
            let items = source.dropFirst("system-except:".count).split(separator: ",", omittingEmptySubsequences: false).map { $0.trimmingCharacters(in: .whitespaces) }
            guard !items.isEmpty, !items.contains("") else { throw CaptureError("system-except:<pid|app>[,<pid|app>...] needs at least one item") }
            let resolve: () throws -> [AudioProcess] = {
                let all = try listProcesses()
                var out: [AudioProcess] = []
                for it in items {
                    let m = matchProcesses(it, pid: pid_t(it), in: all).filter { $0.pid != getpid() }
                    guard !m.isEmpty else {
                        throw CaptureError("no audio process matches '\(it)' in '\(source)'. A process appears once it starts audio IO; see `sources`.")
                    }
                    out += m.filter { p in !out.contains { $0.pid == p.pid } }
                }
                return out
            }
            let procs = try resolve()
            key = "system-except:" + procs.map { Int($0.pid) }.sorted().map(String.init).joined(separator: ",")
            // By bundle (macOS 26+: also later processes of those apps) only when no item is a pid.
            let byBundle = !items.contains { pid_t($0) != nil }
            make = { _ in try TapStream(system: true, mute: mute, ringSeconds: ringS, byBundle: byBundle, resolve: resolve) }
        } else if source.hasPrefix("app:") || source.hasPrefix("pid:") {
            let q = String(source.dropFirst(4))
            let pid: pid_t? = source.hasPrefix("pid:") ? pid_t(q) : nil
            if source.hasPrefix("pid:"), pid == nil { throw CaptureError("pid:<n> needs a number") }
            let resolve: () throws -> [AudioProcess] = {
                let procs = try findProcesses(q, pid: pid).filter { $0.pid != getpid() }
                guard !procs.isEmpty else {
                    throw CaptureError("no audio process matches '\(source)'. A process appears once it starts audio IO; see `sources`.")
                }
                return procs
            }
            let procs = try resolve()
            key = "app:" + procs.map { Int($0.pid) }.sorted().map(String.init).joined(separator: ",")
            make = { _ in try TapStream(system: false, mute: mute, ringSeconds: ringS, byBundle: pid == nil, resolve: resolve) }
        } else if source.hasPrefix("device:") {
            let q = String(source.dropFirst(7))
            // Input devices first: a headset's output and microphone are two devices with one name.
            let all = try listDevices()
            guard let dev = findDevice(q, in: all.filter { $0.inputChannels > 0 }) ?? findDevice(q, in: all) else {
                throw CaptureError("no device matches '\(q)' (see `sources` devices)")
            }
            key = "device:" + dev.uid
            make = { _ in try DeviceStream(device: dev, ringSeconds: ringS) }
        } else if let (b, t, _) = parseTab(source) {
            guard mode == "hook" || mode == "tabcapture" else { throw CaptureError("mode must be hook or tabcapture") }
            key = "tab:\(b):\(t):\(mode)"
            make = { [bridge] id in try bridge.openTab(browser: b, tab: t, streamNumber: id, mode: mode, mute: mute, ringSeconds: ringS) }
        } else {
            throw CaptureError("unknown source '\(source)': use system, system-except:<pid|app>[,...], app:<bundle id|name>, pid:<n>, device:<uid|name>, tab:<browser>:<tab>")
        }
        if !key.hasPrefix("device:") { key += mute ? "|muted" : "|unmuted" }  // a device input has nothing to mute

        // Per key: a slow open (a tab handshake waits up to 5 s) never holds up opens of other sources.
        let keyLock = lock.withLock { () -> NSLock in
            if let l = keyLocks[key] { return l }
            let l = NSLock(); keyLocks[key] = l; return l
        }
        keyLock.lock(); defer { keyLock.unlock() }
        // Lookup and lease in ONE lock section: the sweeper cannot drop the stream in between.
        let shared = lock.withLock { () -> Entry? in
            guard let e = entries.values.first(where: { $0.key == key }) else { return nil }
            e.leases.append(Lease(client)); return e
        }
        if let e = shared {
            var r = openResult(e, shared: true)
            // A live ring cannot grow (its storage is written lock-free by a real-time thread and read by other
            // lease holders), so a shared open keeps the existing ring_s and says so.
            if ringS > e.stream.ring.seconds {
                r["requested_ring_s"] = ringS
                r["warning_ring_s"] = "stream \(e.id) is shared and keeps its ring_s \(e.stream.ring.seconds) s (asked \(ringS) s); snapshots reach back only that far"
            }
            return r
        }
        // Taps need System Audio Recording: a clear error now instead of a stream of zeros.
        if !key.hasPrefix("device:") && !key.hasPrefix("tab:") { try requireAudioCapturePermission() }
        let id = lock.withLock { () -> Int in let i = nextID; nextID += 1; return i }
        let stream = try make(id)
        let e = Entry(id: id, key: key, source: source, mute: mute, stream: stream)
        e.seen = (alive: stream.sourceAlive, stalled: false, rebuilds: 0, holes: [:])  // a change before the first sweep still counts
        e.leases.append(Lease(client))
        lock.withLock { entries[id] = e; idleSince = nowUnix() }
        log("stream \(id) opened: \(source) (\(key)) for \(client)")
        events.add("stream", "stream_opened", ["stream_id": id, "source": source, "kind": stream.kind, "muted_source": mute, "client": client])
        return openResult(e, shared: false)
    }

    private func openResult(_ e: Entry, shared: Bool) -> [String: Any] {
        let r = e.stream.ring
        let d: [String: Any] = ["ok": true, "stream_id": e.id, "shared": shared, "kind": e.stream.kind, "source": e.source,
                "rate": r.rate, "channels": r.channels, "ring_s": r.seconds, "opened_unix": e.openedUnix,
                "leases": lock.withLock { e.leases.count }, "muted_source": e.mute, "detail": e.stream.sourceJSON]
                .merging(e.stream.captureMeta) { a, _ in a }
        return d.merging(aliveInfo(e)) { _, b in b }
    }

    private func closeStream(_ req: [String: Any]) throws -> [String: Any] {
        guard let sid = (req["stream_id"] as? NSNumber)?.intValue else { throw CaptureError("stream_id is required") }
        let client = req["client"] as? String
        let (e, closed, left): (Entry, Bool, Int) = try lock.withLock {
            guard let e = entries[sid] else { throw CaptureError("no stream \(sid) (see `streams`)") }
            if let client {
                guard let i = e.leases.lastIndex(where: { $0.client == client }) else {
                    throw CaptureError("client '\(client)' holds no lease on stream \(sid)")
                }
                e.leases.remove(at: i)
            } else if !e.leases.isEmpty { e.leases.removeLast() }
            let closed = e.leases.isEmpty
            if closed { entries[sid] = nil }
            return (e, closed, e.leases.count)
        }
        if closed {
            e.stream.stop(); log("stream \(sid) (\(e.source)) closed")
            events.add("stream", "stream_closed", ["stream_id": sid, "source": e.source, "reason": "closed"])
        }
        return ["ok": true, "stream_id": sid, "closed": closed, "leases": left]
    }
}

// MARK: - events and diagnosis (audiorouter ideas 4 and 6)

extension Daemon {
    /// `events {after_seq, epoch, limit, categories}`: the event cursor. A first call (no epoch), another epoch, or a
    /// cursor whose events were dropped also gets resync_required and a snapshot of sources + streams now.
    func readEvents(_ req: [String: Any]) throws -> [String: Any] {
        let after = (req["after_seq"] as? NSNumber)?.int64Value ?? 0
        guard after >= 0 else { throw CaptureError("after_seq must be >= 0") }
        let limit = (req["limit"] as? NSNumber)?.intValue ?? 200
        guard (1...events.capacity).contains(limit) else { throw CaptureError("limit must be in [1, \(events.capacity)]") }
        var cats: Set<String>?
        if let c = req["categories"], !(c is NSNull) {
            let list = (c as? [String]) ?? (c as? String)?.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
            guard let list, !list.isEmpty, Set(list).isSubset(of: EventLog.categories) else {
                throw CaptureError("categories must be a list of \(EventLog.categories.sorted().joined(separator: ", "))")
            }
            cats = Set(list)
        }
        let r = events.read(after: after, epoch: req["epoch"] as? String, limit: limit, categories: cats)
        var d: [String: Any] = ["ok": true, "epoch": events.epoch, "events": r.events, "last_seq": r.lastSeq,
                                "oldest_seq": r.oldestSeq, "more": r.more, "log_capacity": events.capacity,
                                "next_after_seq": r.more ? (r.events.last?["seq"] ?? r.lastSeq) : r.lastSeq,
                                "resync_required": r.resync != nil]
        if let why = r.resync {
            var snap = try sources(nil)
            snap["ok"] = nil
            snap["streams"] = lock.withLock { entries.values.sorted { $0.id < $1.id } }.map(describe)
            d["resync_reason"] = why
            d["snapshot"] = snap
            d["snapshot_seq"] = r.lastSeq  // the snapshot was taken after this seq: it already reflects those events
        }
        return d
    }

    /// `diagnose {stream_id, window_s=1, threshold_db=-60}`: why a stream is silent. Checks run in a fixed order
    /// (permission, source, muted by another earshot stream, stream running, signal) and the first failing one is
    /// the `cause`, with a `remedy`. Only what this daemon can see: a mute by another daemon or app is invisible.
    func diagnose(_ e: Entry, _ req: [String: Any]) throws -> [String: Any] {
        let w = num(req["window_s"]) ?? 1.0
        guard w > 0 else { throw CaptureError("window_s must be > 0") }
        let thr = num(req["threshold_db"]) ?? -60
        let ring = e.stream.ring
        let l = ring.levels(window: min(w, ring.seconds))
        let silent = l.frames == 0 || (l.rmsDB ?? -.infinity) < thr
        var checks: [[String: Any]] = []
        var cause: [String: Any]?
        func check(_ name: String, _ ok: Bool?, _ detail: String, _ remedy: String = "") {
            var c: [String: Any] = ["check": name, "ok": ok ?? NSNull(), "detail": detail]
            if ok == false { c["remedy"] = remedy; if cause == nil { cause = c } }
            checks.append(c)
        }
        let all = (try? listProcesses()) ?? []
        let playing = { (pids: Set<pid_t>) in all.filter { $0.playing && pids.contains($0.pid) } }
        var tccUnknown = false

        if let tap = e.stream as? TapStream {
            let tcc = tccAudioCapturePreflight()
            tccUnknown = tcc != "granted" && tcc != "denied"
            check("permission", tcc == "granted" ? true : tcc == "denied" ? false : nil, "System Audio Recording (TCC): \(tcc)",
                  "allow the app that runs earshot in System Settings > Privacy & Security > Screen & System Audio Recording, then restart it")
            let pids = Set(tap.processes.map { $0.pid })
            if tap.system {
                let others = all.filter { $0.playing && $0.pid != getpid() && !pids.contains($0.pid) }
                check("source_playing", !others.isEmpty, others.isEmpty ? "no process is running audio output (kAudioProcessPropertyIsRunningOutput)"
                      : "\(others.count) process(es) running output: " + others.prefix(5).map { "\($0.name) (\($0.pid))" }.joined(separator: ", "),
                      "start playback somewhere; an idle Mac outputs nothing (the stream records quiet fill)")
                if (tap.captureMeta["tap_mode"] as? String) == "native" {
                    let dev = tap.captureMeta["tap_device"] as? String ?? "?"
                    let missed = TapStream.systemMissedNow(excluding: tap.processes, tapped: tap.tappedDevice)
                    check("hears_all_outputs", missed.isEmpty, missed.isEmpty
                          ? "every playing process plays to \(dev), the device this native tap reads"
                          : "this native tap of \(dev) does not hear: " + TapStream.describeMissed(missed),
                          "the stream rebuilds as a global stereo mixdown within about 1 s (a labelled reanchor); for native channels open device:<that device> or pid:<pid>")
                }
            } else {
                let alive = tap.sourceAlive
                let list = pids.sorted().map(String.init).joined(separator: ",")
                check("source_alive", alive, alive ? "tapped process(es) \(list) exist" : "tapped process(es) \(list) exited",
                      tap.followsApp ? "start the app again: this app: stream re-resolves it" : "close this stream and open the new pid")
                if alive {
                    let on = playing(pids)
                    check("source_playing", !on.isEmpty, on.isEmpty ? "none of \(list) is running audio output (kAudioProcessPropertyIsRunningOutput)"
                          : "running output: " + on.map { String($0.pid) }.joined(separator: ","),
                          "start playback in the app; a paused or idle app sends nothing (the stream records quiet fill)")
                }
            }
        } else if let dev = e.stream as? DeviceStream {
            let alive = deviceAlive(dev.device.id)
            check("device_alive", alive, "\(dev.device.name): \(alive ? "alive" : "not alive (unplugged or removed)")",
                  "reconnect the device, then reopen the stream")
            // A loopback device (it has outputs too) hears only what processes play into it.
            if alive && dev.device.outputChannels > 0 {
                let feeders = all.filter { $0.playing && processOutputDevices($0.object).contains(dev.device.id) }
                check("source_playing", !feeders.isEmpty, feeders.isEmpty ? "no process is playing into \(dev.device.name)"
                      : "playing into it: " + feeders.map { "\($0.name) (\($0.pid))" }.joined(separator: ", "),
                      "route a player or tab to \(dev.device.name) (play_to_device, route_tab, the app's output setting)")
                let fp = Set(feeders.map { $0.pid })
                let muters = lock.withLock { entries.values.filter { $0.id != e.id && $0.mute } }.filter { m in
                    (m.stream as? TapStream).map { !Set($0.processes.map { $0.pid }).isDisjoint(with: fp) || $0.system } ?? false
                }.map { $0.id }.sorted()
                if !feeders.isEmpty {
                    check("not_muted_elsewhere", muters.isEmpty, muters.isEmpty ? "no muted earshot tap of those processes in this daemon"
                          : "stream(s) \(muters.map(String.init).joined(separator: ",")) hold a muted tap of a process playing into \(dev.device.name): muted_when_tapped silences it at the device",
                          "close stream(s) \(muters.map(String.init).joined(separator: ",")) or reopen them with mute=false")
                }
            }
        } else if let tab = e.stream as? TabStream {
            let src = "tab:\(tab.browser):\(tab.tab)"
            check("browser_connected", tab.browserConnected, "browser \(tab.browser) \(tab.browserConnected ? "connected" : "disconnected")",
                  "open the browser / reload the earshot extension; the stream re-attaches when the same browser_id reconnects")
            if tab.browserConnected {
                let info = bridge.tabsJSON.first { ($0["source"] as? String) == src }
                check("tab_exists", info != nil, info != nil ? "the tab is open" : "the tab is no longer open", "close this stream; open the new tab's source")
                if let info {
                    if tab.mute {
                        check("tab_audible", nil, "not judged: this stream mutes the tab, so Chrome's audible flag is off")
                    } else {
                        let aud = (info["audible"] as? Bool) ?? false
                        check("tab_audible", aud, aud ? "Chrome reports the tab audible" : "Chrome reports the tab not audible: media paused, or its AudioContext suspended",
                              "start playback in the tab (a suspended AudioContext resumes on a user gesture)")
                    }
                    let joined = TabStream.newestPerSource((tab.captureMeta["tab_sources"] as? [[String: Any]]) ?? [])
                    check("tab_source_joined", !joined.isEmpty, joined.isEmpty ? "no page audio source has joined this tab stream" : "\(joined.count) page source(s) joined",
                          tab.mode == "hook" ? "reload the page (pages open before the extension loaded are not hooked) and start playback"
                                             : "start playback in the tab")
                    if !joined.isEmpty {
                        let inMix = joined.filter { $0["omitted"] == nil }
                        check("tab_source_rate", !inMix.isEmpty, inMix.isEmpty ? "every page source runs at another rate than the stream's \(Int(ring.rate)) Hz, so none is mixed"
                              : "\(inMix.count) source(s) at the stream's rate", "close and reopen the stream while the page's audio is playing")
                    }
                }
            }
        }
        let stalled = e.stream.stalled
        let why = ring.stats.stallReason ?? e.rebuildLock.withLock { e.rebuildError }
        check("stream_running", !stalled, stalled ? "stalled: \(why ?? "no audio from the device or aggregate for 2 s")" : "running",
              "a tap is rebuilt automatically (watch rebuild_error); a device or tab stream: reopen it")
        if l.frames == 0 {
            check("signal", false, "the stream holds no audio yet", "wait for audio, or see the checks above")
        } else if l.peakDB == nil {
            check("signal", false, "frames arrive but every sample is exactly zero: the source itself outputs digital silence (paused media, muted or zero volume inside the app)"
                  + (tccUnknown ? "; TCC could not say whether System Audio Recording is granted, and a tap without it also reads zero" : ""),
                  "unmute or raise the volume inside the source, or start its media")
        } else {
            let rms = l.rmsDB ?? -.infinity
            check("signal", rms >= thr, String(format: "rms %.1f dBFS over %.2f s (threshold %.1f)", rms, Double(l.frames) / ring.rate, thr),
                  "the source is very quiet, not silent: raise it, or lower threshold_db")
        }
        var d: [String: Any] = ["ok": true, "stream_id": e.id, "source": e.source, "kind": e.stream.kind, "silent": silent,
                                "level": ["peak_db": dbJSON(l.peakDB), "rms_db": dbJSON(l.rmsDB), "frames": l.frames],
                                "window_s": w, "threshold_db": thr, "checks": checks,
                                "scope": "what this daemon sees: a mute by another earshot daemon or another app (SoundSource etc.) is not visible"]
        d["cause"] = silent ? (cause?["check"] ?? NSNull()) : NSNull()
        d["detail"] = silent ? (cause?["detail"] ?? NSNull()) : "not silent (rms above threshold_db)"
        d["remedy"] = silent ? (cause?["remedy"] ?? NSNull()) : NSNull()
        return d.merging(levelLabels(e.stream.captureMeta)) { a, _ in a }
    }
}
