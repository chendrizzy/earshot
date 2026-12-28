// Core Audio property helpers, process and device inventory.
import AppKit
import CoreAudio
import Foundation

public struct CaptureError: Error, CustomStringConvertible {
    public let message: String
    public init(_ message: String) { self.message = message }
    public var description: String { message }
}

func check(_ status: OSStatus, _ what: String) throws {
    if status != noErr { throw CaptureError("\(what) failed (OSStatus \(status))") }
}

func address(_ selector: AudioObjectPropertySelector,
             _ scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal) -> AudioObjectPropertyAddress {
    AudioObjectPropertyAddress(mSelector: selector, mScope: scope, mElement: kAudioObjectPropertyElementMain)
}

func readValue<T>(_ obj: AudioObjectID, _ selector: AudioObjectPropertySelector, _ initial: T,
                  scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal) throws -> T {
    var addr = address(selector, scope)
    var value = initial
    var size = UInt32(MemoryLayout<T>.size)
    try check(AudioObjectGetPropertyData(obj, &addr, 0, nil, &size, &value), "read property \(selector)")
    return value
}

func readArray(_ obj: AudioObjectID, _ selector: AudioObjectPropertySelector,
               scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal) throws -> [AudioObjectID] {
    var addr = address(selector, scope)
    var size: UInt32 = 0
    try check(AudioObjectGetPropertyDataSize(obj, &addr, 0, nil, &size), "size of \(selector)")
    var ids = [AudioObjectID](repeating: 0, count: Int(size) / MemoryLayout<AudioObjectID>.size)
    if ids.isEmpty { return [] }
    try check(AudioObjectGetPropertyData(obj, &addr, 0, nil, &size, &ids), "read \(selector)")
    return ids
}

func readString(_ obj: AudioObjectID, _ selector: AudioObjectPropertySelector) -> String? {
    var addr = address(selector)
    var value: Unmanaged<CFString>?
    var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
    guard AudioObjectGetPropertyData(obj, &addr, 0, nil, &size, &value) == noErr, let v = value else { return nil }
    return v.takeRetainedValue() as String
}

// MARK: - Processes

public struct AudioProcess {
    public let object: AudioObjectID
    public let pid: pid_t
    public let bundleID: String
    public let name: String
    public let playing: Bool
    /// Set when this process matched only because macOS names `responsibleFor` as its responsible app
    /// (e.g. Safari's com.apple.WebKit.GPU helper plays Safari's audio).
    public var responsibleFor: pid_t? = nil

    public var json: [String: Any] {
        var j: [String: Any] = ["pid": pid, "bundle_id": bundleID, "name": name, "playing": playing]
        if let r = responsibleFor { j["responsible_pid"] = r }
        return j
    }
}

/// The app macOS holds responsible for `pid` (private libquarantine SPI, as FineTune uses; nil if unavailable).
private let responsiblePidFn: (@convention(c) (pid_t) -> pid_t)? = {
    guard let sym = dlsym(UnsafeMutableRawPointer(bitPattern: -2), "responsibility_get_pid_responsible_for_pid") else { return nil }
    return unsafeBitCast(sym, to: (@convention(c) (pid_t) -> pid_t).self)
}()

public func responsiblePid(_ pid: pid_t) -> pid_t? {
    guard let f = responsiblePidFn else { return nil }
    let r = f(pid)
    return r > 0 ? r : nil
}

func processName(_ pid: pid_t) -> String {
    var buf = [CChar](repeating: 0, count: 1024)
    return proc_name(pid, &buf, UInt32(buf.count)) > 0 ? String(cString: buf) : ""
}

/// The processes a source names. A pid is one HAL translate plus that process's own reads: listProcesses costs ~3
/// coreaudiod round trips per client (52 here), measured 1-2 s per list while a player starts, and a pid: open lists twice.
public func findProcesses(_ query: String, pid: pid_t?) throws -> [AudioProcess] {
    guard let pid else { return matchProcesses(query, pid: nil, in: try listProcesses()) }
    var addr = address(kAudioHardwarePropertyTranslatePIDToProcessObject)
    var p = pid, obj = AudioObjectID(kAudioObjectUnknown), size = UInt32(MemoryLayout<AudioObjectID>.size)
    guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, UInt32(MemoryLayout<pid_t>.size), &p,
                                     &size, &obj) == noErr, obj != kAudioObjectUnknown else { return [] }
    return [audioProcess(obj)]
}

func audioProcess(_ obj: AudioObjectID) -> AudioProcess {
    let pid = (try? readValue(obj, kAudioProcessPropertyPID, pid_t(-1))) ?? -1
    let bundle = readString(obj, kAudioProcessPropertyBundleID) ?? ""
    let running = (try? readValue(obj, kAudioProcessPropertyIsRunningOutput, UInt32(0))) ?? 0
    let name = NSRunningApplication(processIdentifier: pid)?.localizedName ?? processName(pid)
    return AudioProcess(object: obj, pid: pid, bundleID: bundle, name: name, playing: running != 0)
}

public func listProcesses() throws -> [AudioProcess] {
    try readArray(AudioObjectID(kAudioObjectSystemObject), kAudioHardwarePropertyProcessObjectList).map(audioProcess)
}

/// Matches bundle ID exactly, a helper of it ("<id>.<suffix>"), or the app name (case-insensitive), plus a helper
/// with an unrelated bundle id (Safari's com.apple.WebKit.GPU, a browser's renamed helper) whose responsible app
/// matches. A process that belongs to another running app (its bundle id extends that app's, e.g. Chrome for Testing
/// launched from a terminal is "responsible" to the terminal) never joins. A pid: query is exact.
public func matchProcesses(_ query: String, pid: pid_t?, in all: [AudioProcess],
                           responsible: (pid_t) -> pid_t? = responsiblePid,
                           appOf: (pid_t) -> (bundle: String, name: String)? = runningApp,
                           regularApps: () -> [String] = regularAppBundles) -> [AudioProcess] {
    if let pid { return all.filter { $0.pid == pid } }
    let q = query.lowercased()
    func hits(_ b: String, _ n: String) -> Bool {
        let b = b.lowercased()
        return b == q || b.hasPrefix(q + ".") || n.lowercased() == q
    }
    let direct = all.filter { hits($0.bundleID, $0.name) }
    let pids = Set(direct.map { $0.pid })
    var apps: [String]?
    let helpers: [AudioProcess] = all.compactMap { p in
        guard !pids.contains(p.pid), let r = responsible(p.pid), r != p.pid, let app = appOf(r),
              hits(app.bundle, app.name) else { return nil }
        let b = p.bundleID.lowercased()
        if apps == nil { apps = regularApps().map { $0.lowercased() } }
        if apps!.contains(where: { $0 != app.bundle.lowercased() && (b == $0 || b.hasPrefix($0 + ".")) }) { return nil }
        var h = p; h.responsibleFor = r; return h
    }
    return direct + helpers
}

public func runningApp(_ pid: pid_t) -> (bundle: String, name: String)? {
    guard let a = NSRunningApplication(processIdentifier: pid) else { return nil }
    return (a.bundleIdentifier ?? "", a.localizedName ?? processName(pid))
}

public func regularAppBundles() -> [String] {
    NSWorkspace.shared.runningApplications.filter { $0.activationPolicy == .regular }.compactMap { $0.bundleIdentifier }
}

// MARK: - Devices

public struct AudioDeviceInfo {
    public let id: AudioObjectID
    public let uid: String
    public let name: String
    public let inputChannels: Int
    public let outputChannels: Int
    public let sampleRate: Double
    public let transport: String
    public let isDefaultOutput: Bool
    public let isDefaultInput: Bool

    public var json: [String: Any] {
        ["uid": uid, "name": name, "input_channels": inputChannels, "output_channels": outputChannels,
         "sample_rate": sampleRate, "transport": transport,
         "default_output": isDefaultOutput, "default_input": isDefaultInput]
    }
}

func channelCount(_ dev: AudioObjectID, _ scope: AudioObjectPropertyScope) -> Int {
    var addr = address(kAudioDevicePropertyStreamConfiguration, scope)
    var size: UInt32 = 0
    guard AudioObjectGetPropertyDataSize(dev, &addr, 0, nil, &size) == noErr, size > 0 else { return 0 }
    let raw = UnsafeMutableRawPointer.allocate(byteCount: Int(size), alignment: 16)
    defer { raw.deallocate() }
    guard AudioObjectGetPropertyData(dev, &addr, 0, nil, &size, raw) == noErr else { return 0 }
    let abl = UnsafeMutableAudioBufferListPointer(raw.assumingMemoryBound(to: AudioBufferList.self))
    return abl.reduce(0) { $0 + Int($1.mNumberChannels) }
}

func isBluetooth(_ dev: AudioObjectID) -> Bool {
    let t = (try? readValue(dev, kAudioDevicePropertyTransportType, UInt32(0))) ?? 0
    return t == kAudioDeviceTransportTypeBluetooth || t == kAudioDeviceTransportTypeBluetoothLE
}

func transportName(_ t: UInt32) -> String {
    switch t {
    case kAudioDeviceTransportTypeBuiltIn: return "built-in"
    case kAudioDeviceTransportTypeUSB: return "usb"
    case kAudioDeviceTransportTypeBluetooth, kAudioDeviceTransportTypeBluetoothLE: return "bluetooth"
    case kAudioDeviceTransportTypeVirtual: return "virtual"
    case kAudioDeviceTransportTypeAggregate: return "aggregate"
    case kAudioDeviceTransportTypeHDMI, kAudioDeviceTransportTypeDisplayPort: return "display"
    case kAudioDeviceTransportTypeAirPlay: return "airplay"
    case kAudioDeviceTransportTypeThunderbolt: return "thunderbolt"
    default: return "other"
    }
}

public func defaultDevice(input: Bool) -> AudioObjectID {
    (try? readValue(AudioObjectID(kAudioObjectSystemObject),
                    // Apps play to the default output (the "system output" is for alert sounds and can differ).
                    input ? kAudioHardwarePropertyDefaultInputDevice : kAudioHardwarePropertyDefaultOutputDevice,
                    AudioObjectID(0))) ?? 0
}

public func listDevices() throws -> [AudioDeviceInfo] {
    let defOut = defaultDevice(input: false), defIn = defaultDevice(input: true)
    return try readArray(AudioObjectID(kAudioObjectSystemObject), kAudioHardwarePropertyDevices).compactMap { dev in
        guard let uid = readString(dev, kAudioDevicePropertyDeviceUID) else { return nil }
        // Our own private aggregates are not user devices.
        let name = readString(dev, kAudioObjectPropertyName) ?? uid
        if name.hasPrefix("earshot-") { return nil }
        let rate = (try? readValue(dev, kAudioDevicePropertyNominalSampleRate, Float64(0))) ?? 0
        let transport = (try? readValue(dev, kAudioDevicePropertyTransportType, UInt32(0))) ?? 0
        return AudioDeviceInfo(id: dev, uid: uid, name: name,
                               inputChannels: channelCount(dev, kAudioObjectPropertyScopeInput),
                               outputChannels: channelCount(dev, kAudioObjectPropertyScopeOutput),
                               sampleRate: rate, transport: transportName(transport),
                               isDefaultOutput: dev == defOut, isDefaultInput: dev == defIn)
    }
}

/// Exact UID, else case-insensitive name.
public func findDevice(_ query: String, in all: [AudioDeviceInfo]) -> AudioDeviceInfo? {
    all.first { $0.uid == query } ?? all.first { $0.name.lowercased() == query.lowercased() }
}

// MARK: - Clock

private let timebase: (numer: UInt32, denom: UInt32) = {
    var tb = mach_timebase_info_data_t()
    mach_timebase_info(&tb)
    return (tb.numer, tb.denom)
}()

/// Wall minus host seconds now. The wall read is bracketed by two host reads (tightest of up to 4 tries): a
/// thread preempted between an unbracketed pair would skew the mapping by its time off-CPU (load 15-120 here).
func wallMinusHostSeconds() -> Double {
    var best = UInt64.max, off = 0.0
    for _ in 0..<4 {
        let h0 = mach_absolute_time()
        var ts = timespec()
        clock_gettime(CLOCK_REALTIME, &ts)
        let h1 = mach_absolute_time()
        if h1 &- h0 < best {
            best = h1 &- h0
            off = Double(ts.tv_sec) + Double(ts.tv_nsec) / 1e9 - hostSeconds(h0 + (h1 &- h0) / 2)
        }
        if hostSeconds(best) < 20e-6 { break }
    }
    return off
}

/// Wall-clock seconds for a mach host time. No allocation; safe on the audio thread.
func unixTime(ofHostTime host: UInt64) -> Double { hostSeconds(host) + wallMinusHostSeconds() }

public func nowUnix() -> Double { Date().timeIntervalSince1970 }

let hostSecondsPerTick = Double(timebase.numer) / Double(timebase.denom) / 1e9

/// Seconds on the host (mach) clock. A pure scale of the HAL's own timestamps: no wall-clock read, no jitter.
func hostSeconds(_ host: UInt64) -> Double { Double(host) * Double(timebase.numer) / Double(timebase.denom) / 1e9 }

/// Replace NaN/inf (invalid JSON) with null, recursively.
func jsonSafe(_ v: Any) -> Any {
    switch v {
    case let n as NSNumber:  // keeps Bool/Int as they are (a Double cast would turn true into 1)
        if CFGetTypeID(n) == CFBooleanGetTypeID() { return n }
        return n.doubleValue.isFinite ? n : NSNull()
    case let a as [Any]: return a.map(jsonSafe)
    case let m as [String: Any]: return m.mapValues(jsonSafe)
    default: return v
    }
}

public func jsonString(_ raw: Any) -> String {
    let obj = jsonSafe(raw)
    guard JSONSerialization.isValidJSONObject(obj),
          let data = try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys]) else {
        return #"{"ok":false,"error":"internal: response not JSON-serializable"}"#
    }
    return String(data: data, encoding: .utf8)!
}

// MARK: - Device timing, streams, listeners

func nominalRate(_ dev: AudioObjectID) -> Double {
    (try? readValue(dev, kAudioDevicePropertyNominalSampleRate, Float64(0))) ?? 0
}

/// Channels of each stream of `dev` in `scope` (one buffer per stream in the stream configuration).
func streamChannels(_ dev: AudioObjectID, _ scope: AudioObjectPropertyScope) -> [Int] {
    var addr = address(kAudioDevicePropertyStreamConfiguration, scope)
    var size: UInt32 = 0
    guard AudioObjectGetPropertyDataSize(dev, &addr, 0, nil, &size) == noErr, size > 0 else { return [] }
    let raw = UnsafeMutableRawPointer.allocate(byteCount: Int(size), alignment: 16)
    defer { raw.deallocate() }
    guard AudioObjectGetPropertyData(dev, &addr, 0, nil, &size, raw) == noErr else { return [] }
    return UnsafeMutableAudioBufferListPointer(raw.assumingMemoryBound(to: AudioBufferList.self)).map { Int($0.mNumberChannels) }
}

/// Frames between a device IO timestamp and the audio being heard (output) or arriving at the converter
/// (input): device latency + safety offset + the first stream's latency, as the HAL reports them.
func deviceLatencyFrames(_ dev: AudioObjectID, input: Bool) -> UInt32 {
    let scope = input ? kAudioObjectPropertyScopeInput : kAudioObjectPropertyScopeOutput
    let lat = (try? readValue(dev, kAudioDevicePropertyLatency, UInt32(0), scope: scope)) ?? 0
    let safety = (try? readValue(dev, kAudioDevicePropertySafetyOffset, UInt32(0), scope: scope)) ?? 0
    var streamLat: UInt32 = 0
    if let s = (try? readArray(dev, kAudioDevicePropertyStreams, scope: scope))?.first {
        streamLat = (try? readValue(s, kAudioStreamPropertyLatency, UInt32(0))) ?? 0
    }
    return lat + safety + streamLat
}

/// Output devices a process is doing IO with right now (empty while it does no IO).
func processOutputDevices(_ proc: AudioObjectID) -> [AudioObjectID] {
    (try? readArray(proc, kAudioProcessPropertyDevices, scope: kAudioObjectPropertyScopeOutput)) ?? []
}

/// A Core Audio property listener that removes itself on `remove()` (or deinit).
final class PropertyListener {
    private let obj: AudioObjectID
    private var addr: AudioObjectPropertyAddress
    private let queue: DispatchQueue
    private let block: AudioObjectPropertyListenerBlock
    private var live = false

    init?(_ obj: AudioObjectID, _ selector: AudioObjectPropertySelector,
          scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal, queue: DispatchQueue,
          _ handler: @escaping () -> Void) {
        self.obj = obj
        addr = address(selector, scope)
        self.queue = queue
        block = { _, _ in handler() }
        guard obj != 0, AudioObjectAddPropertyListenerBlock(obj, &addr, queue, block) == noErr else { return nil }
        live = true
    }

    func remove() {
        if live { AudioObjectRemovePropertyListenerBlock(obj, &addr, queue, block) }
        live = false
    }

    deinit { remove() }
}
