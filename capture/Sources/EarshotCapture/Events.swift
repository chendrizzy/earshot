// Event cursor (audiorouter idea 4): a bounded log of what changed, read with `events {after_seq, epoch}`.
// Producers: Core Audio property listeners (processes, devices; no polling), the daemon's open/close paths and its
// existing 1 s sweeper (stream state diffs), and the tab bridge's text messages. Nothing runs in an IO callback.
import CoreAudio
import Foundation

public final class EventLog: @unchecked Sendable {
    public static let categories: Set<String> = ["process", "device", "stream", "tab"]
    /// New per daemon start: a cursor from another epoch is meaningless here.
    public let epoch = UUID().uuidString.lowercased()
    public let capacity: Int
    private let lock = NSLock()
    private var buf: [[String: Any]] = []
    private var nextSeq: Int64 = 1

    public init(capacity: Int = 2048) { self.capacity = max(1, capacity) }

    public func add(_ category: String, _ type: String, _ fields: [String: Any] = [:]) {
        lock.withLock {
            var e = fields
            e["seq"] = nextSeq; e["unix"] = nowUnix(); e["category"] = category; e["type"] = type
            nextSeq += 1
            buf.append(e)
            if buf.count > capacity { buf.removeFirst(buf.count - capacity) }
        }
    }

    public var lastSeq: Int64 { lock.withLock { nextSeq - 1 } }

    /// Events with seq > after_seq, oldest first, at most `limit`, filtered by category. `resync` says why the
    /// caller's cursor cannot be continued (no or another epoch, or events after it were dropped); then the events
    /// are every one still held, and the caller must take a fresh snapshot.
    public func read(after: Int64, epoch: String?, limit: Int, categories: Set<String>?)
        -> (events: [[String: Any]], resync: String?, lastSeq: Int64, oldestSeq: Int64, more: Bool) {
        lock.withLock {
            let last = nextSeq - 1
            let oldest = (buf.first?["seq"] as? Int64) ?? nextSeq
            var resync: String?
            if epoch == nil { resync = "no epoch given (first call)" }
            else if epoch != self.epoch { resync = "epoch changed: the daemon restarted" }
            else if after > last { resync = "after_seq \(after) is ahead of this log (last \(last))" }
            else if after < oldest - 1 { resync = "events \(after + 1)..\(oldest - 1) were dropped (log holds \(capacity))" }
            let from = resync == nil ? after : 0
            var out: [[String: Any]] = [], more = false
            for e in buf where (e["seq"] as! Int64) > from {
                if let c = categories, !c.contains(e["category"] as! String) { continue }
                if out.count >= limit { more = true; break }
                out.append(e)
            }
            return (out, resync, last, oldest, more)
        }
    }
}

/// Core Audio listeners that turn HAL changes into events: process objects appearing / disappearing and starting /
/// stopping output (kAudioProcessPropertyIsRunningOutput), devices added / removed, nominal rate changes, the
/// default output changing. Our own aggregates (`earshot-`) and our own process are left out.
final class HALWatcher {
    private let log: EventLog
    private let q = DispatchQueue(label: "earshot.hal.events")
    private var listeners: [PropertyListener] = []
    private var procListeners: [AudioObjectID: [PropertyListener]] = [:]
    private var rateListeners: [AudioObjectID: PropertyListener] = [:]
    private var procs: [AudioObjectID: AudioProcess] = [:]
    private var devs: [AudioObjectID: (uid: String, name: String, rate: Double)] = [:]
    private var defaultOut = AudioObjectID(0)

    init(log: EventLog) {
        self.log = log
        q.sync {
            refreshProcesses(emit: false)
            refreshDevices(emit: false)
            defaultOut = defaultDevice(input: false)
            let sys = AudioObjectID(kAudioObjectSystemObject)
            listeners = [
                PropertyListener(sys, kAudioHardwarePropertyProcessObjectList, queue: q) { [weak self] in self?.refreshProcesses(emit: true) },
                PropertyListener(sys, kAudioHardwarePropertyDevices, queue: q) { [weak self] in self?.refreshDevices(emit: true) },
                PropertyListener(sys, kAudioHardwarePropertyDefaultOutputDevice, queue: q) { [weak self] in self?.defaultChanged() },
            ].compactMap { $0 }
        }
    }

    private func refreshProcesses(emit: Bool) {
        // Reads only new process objects: a full listProcesses per change (~3 coreaudiod round trips per process)
        // ran beside every tap open, since a new player is what changes the list.
        let objs = (try? readArray(AudioObjectID(kAudioObjectSystemObject), kAudioHardwarePropertyProcessObjectList)) ?? []
        let ids = Set(objs)
        for (obj, p) in procs where !ids.contains(obj) {
            procs[obj] = nil; procListeners.removeValue(forKey: obj)?.forEach { $0.remove() }
            if emit { log.add("process", "process_gone", p.json) }
        }
        for p in objs.filter({ procs[$0] == nil }).map(audioProcess) where p.pid != getpid() {
            procs[p.object] = p
            // A listener on IsRunningOutput alone gave no event for afplay (macOS 27.2); with IsRunning (FineTune's) it does.
            procListeners[p.object] = [kAudioProcessPropertyIsRunning, kAudioProcessPropertyIsRunningOutput].compactMap { sel in
                PropertyListener(p.object, sel, queue: q) { [weak self] in self?.outputChanged(p.object) }
            }
            if emit { log.add("process", "process_appeared", p.json) }
        }
    }

    private func outputChanged(_ obj: AudioObjectID) {
        guard let p = procs[obj] else { return }
        let on = ((try? readValue(obj, kAudioProcessPropertyIsRunningOutput, UInt32(0))) ?? 0) != 0
        guard on != p.playing else { return }
        let np = AudioProcess(object: p.object, pid: p.pid, bundleID: p.bundleID, name: p.name, playing: on)
        procs[obj] = np
        log.add("process", on ? "output_started" : "output_stopped", np.json)
    }

    private func refreshDevices(emit: Bool) {
        let now = (try? listDevices()) ?? []  // without our own earshot- aggregates
        let ids = Set(now.map { $0.id })
        for (id, d) in devs where !ids.contains(id) {
            devs[id] = nil; rateListeners.removeValue(forKey: id)?.remove()
            if emit { log.add("device", "device_removed", ["uid": d.uid, "name": d.name]) }
        }
        for d in now where devs[d.id] == nil {
            devs[d.id] = (d.uid, d.name, d.sampleRate)
            rateListeners[d.id] = PropertyListener(d.id, kAudioDevicePropertyNominalSampleRate, queue: q) { [weak self] in
                self?.rateChanged(d.id)
            }
            if emit { log.add("device", "device_added", d.json) }
        }
    }

    private func rateChanged(_ id: AudioObjectID) {
        guard let d = devs[id] else { return }
        let r = nominalRate(id)
        guard r != d.rate else { return }
        devs[id] = (d.uid, d.name, r)
        log.add("device", "rate_changed", ["uid": d.uid, "name": d.name, "from_hz": d.rate, "to_hz": r])
    }

    private func defaultChanged() {
        let now = defaultDevice(input: false)
        guard now != defaultOut else { return }
        let name = { (id: AudioObjectID) -> Any in id == 0 ? NSNull() : (readString(id, kAudioObjectPropertyName) ?? "?") }
        log.add("device", "default_output_changed", ["from": name(defaultOut), "to": name(now),
                                                      "to_uid": readString(now, kAudioDevicePropertyDeviceUID) ?? NSNull()])
        defaultOut = now
    }
}
