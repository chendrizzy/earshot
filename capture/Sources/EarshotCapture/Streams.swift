// Capture streams: a process tap (apps / system) or a device input, each feeding one Ring.
//
// Time reference (shared protocol): every ring is stamped in presentation time, when the audio is heard at
// the output. A tap's IO time is when the tapped mix goes to the device, so it adds that output device's
// latency + safety offset + stream latency; a device input's IO time is after the converter, so it subtracts
// the input latency + safety offset + stream latency. The HAL reports these; `latency_ms` says what was used.
import CoreAudio
import Foundation
import os

public protocol CaptureStream: AnyObject {
    var ring: Ring { get }
    var kind: String { get }
    var sourceJSON: [String: Any] { get }
    func stop()
    var stalled: Bool { get }
    /// false once the captured thing is gone (a tapped process exited); the stream may still be filling silence.
    var sourceAlive: Bool { get }
    /// Shared-protocol fields every clip carries: time_reference, latency_ms, channels, downmixed_from, channels_dropped.
    var captureMeta: [String: Any] { get }
}

extension CaptureStream {
    public var sourceAlive: Bool { true }
    public var captureMeta: [String: Any] {
        ["time_reference": "presentation", "latency_ms": 0.0, "channels": ring.channels,
         "downmixed_from": NSNull(), "channels_dropped": 0]
    }
}

/// shortcut: kill(pid, 0) cannot tell a reused pid from the original; fine for the seconds-to-minutes a stream lives.
func pidAlive(_ pid: pid_t) -> Bool { kill(pid, 0) == 0 || errno == EPERM }

/// No commit for this long while running = stalled.
let stallSeconds = 2.0

func isStalled(_ ring: Ring, startedUnix: Double, running: Bool) -> Bool {
    running && nowUnix() - max(startedUnix, ring.stats.lastCommitUnix) > stallSeconds
}

private func destroyAggregate(_ agg: AudioObjectID, _ proc: AudioDeviceIOProcID?, _ taps: [AudioObjectID]) {
    if let proc, agg != 0 { AudioDeviceStop(agg, proc); AudioDeviceDestroyIOProcID(agg, proc) }
    if agg != 0 { AudioHardwareDestroyAggregateDevice(agg) }
    destroyTaps(taps)
}

private func destroyTaps(_ taps: [AudioObjectID]) {
    for t in taps where t != 0 { AudioHardwareDestroyProcessTap(t) }
}

/// The tap's own description as Core Audio holds it (read back, not what was asked for).
func tapMuteBehavior(_ tap: AudioObjectID) -> CATapMuteBehavior? {
    var addr = address(kAudioTapPropertyDescription)
    var value: Unmanaged<CATapDescription>?
    var size = UInt32(MemoryLayout<Unmanaged<CATapDescription>?>.size)
    guard AudioObjectGetPropertyData(tap, &addr, 0, nil, &size, &value) == noErr, let v = value else { return nil }
    return v.takeRetainedValue().muteBehavior
}

func muteBehaviorName(_ m: CATapMuteBehavior?) -> String {
    switch m {
    case .unmuted?: return "unmuted"
    case .muted?: return "muted"
    case .mutedWhenTapped?: return "muted_when_tapped"
    default: return "unknown"
    }
}

/// TCC's own answer for System Audio Recording (TCCAccessPreflight, a private TCC.framework call, as AudioCap does):
/// "granted" | "denied" | "not_determined" | "unavailable". Under 1 ms; asks nothing, prompts nothing.
func tccAudioCapturePreflight() -> String {
    guard let h = dlopen("/System/Library/PrivateFrameworks/TCC.framework/TCC", RTLD_LAZY),
          let sym = dlsym(h, "TCCAccessPreflight") else { return "unavailable" }
    typealias Preflight = @convention(c) (CFString, CFDictionary?) -> Int
    switch unsafeBitCast(sym, to: Preflight.self)("kTCCServiceAudioCapture" as CFString, nil) {
    case 0: return "granted"
    case 1: return "denied"
    default: return "not_determined"
    }
}

/// System Audio Recording permission. The Chorus probe (sub_100018cbc): create a private, unmuted global tap that
/// excludes nothing (no aggregate, no IO, nothing recorded) and destroy it at once; plus TCC's own preflight, since a
/// tap may be creatable without the permission and then deliver only zeros. `granted` is false only on a definite
/// no. `probeTap: false` skips the tap (it costs ~200-500 ms here) unless TCC gives no answer.
public func audioCapturePermission(probeTap: Bool = true) -> [String: Any] {
    let t0 = nowUnix()
    let tcc = tccAudioCapturePreflight()
    let t1 = nowUnix()
    var st: OSStatus? = nil
    if probeTap || tcc == "unavailable" {
        let desc = CATapDescription(stereoGlobalTapButExcludeProcesses: [])
        desc.uuid = UUID()
        desc.isPrivate = true
        desc.muteBehavior = .unmuted
        var tap = AudioObjectID(kAudioObjectUnknown)
        st = AudioHardwareCreateProcessTap(desc, &tap)
        if st == noErr { AudioHardwareDestroyProcessTap(tap) }
    }
    // TCC's answer wins; without one, a failed tap is a no (Chorus's rule) and a created tap proves nothing.
    let tapFailed = st.map { $0 != noErr } ?? false
    let granted: Any = tcc == "granted" ? true : tcc == "denied" ? false : (tapFailed ? false as Any : NSNull())
    return ["granted": granted, "tcc_preflight": tcc,
            "tap_create": st.map { $0 == noErr ? "ok" : "failed (OSStatus \($0))" } ?? "not probed",
            "tcc_ms": (t1 - t0) * 1000, "tap_probe_ms": st == nil ? NSNull() : (nowUnix() - t1) * 1000,
            "basis": "tcc_preflight is TCC's own answer for kTCCServiceAudioCapture (private TCCAccessPreflight); tap_create: a private unmuted global tap was created and destroyed with no IO (Chorus's probe). Only the granted case was observed on this Mac (macOS 27.2): whether tap creation fails when the permission is denied is not verified, so a created tap alone never counts as granted",
            "settings": "System Settings > Privacy & Security > Screen & System Audio Recording"]
}

/// Before a tap capture: a clear error when the permission is definitely not granted (instead of a clip of zeros).
public func requireAudioCapturePermission() throws {
    let p = audioCapturePermission(probeTap: false)
    if (p["granted"] as? Bool) == false {
        throw CaptureError("System Audio Recording permission is not granted (TCC \(p["tcc_preflight"]!), tap_create \(p["tap_create"]!)): allow the app that runs earshot in System Settings > Privacy & Security > Screen & System Audio Recording")
    }
}

/// Only the last `onCount` input streams of `dev` stay on for `proc` (best effort: avoids opening a
/// duplex device's microphone through the aggregate).
private func useOnlyLastInputStreams(_ dev: AudioObjectID, _ proc: AudioDeviceIOProcID, onCount: Int) {
    guard let streams = try? readArray(dev, kAudioDevicePropertyStreams, scope: kAudioObjectPropertyScopeInput),
          streams.count > onCount else { return }
    let n = streams.count
    let size = MemoryLayout<AudioHardwareIOProcStreamUsage>.offset(of: \.mStreamIsOn)! + 4 * n
    let raw = UnsafeMutableRawPointer.allocate(byteCount: size, alignment: 8)
    defer { raw.deallocate() }
    let u = raw.assumingMemoryBound(to: AudioHardwareIOProcStreamUsage.self)
    u.pointee.mIOProc = unsafeBitCast(proc, to: UnsafeMutableRawPointer.self)
    u.pointee.mNumberStreams = UInt32(n)
    let flags = (raw + MemoryLayout<AudioHardwareIOProcStreamUsage>.offset(of: \.mStreamIsOn)!).assumingMemoryBound(to: UInt32.self)
    for i in 0..<n { flags[i] = i >= n - onCount ? 1 : 0 }
    var addr = address(kAudioDevicePropertyIOProcStreamUsage, kAudioObjectPropertyScopeInput)
    let st = AudioObjectSetPropertyData(dev, &addr, 0, nil, UInt32(size), raw)
    if st != noErr { FileHandle.standardError.write("earshot: stream usage not set (OSStatus \(st))\n".data(using: .utf8)!) }
}

// MARK: - Process tap

func deviceAlive(_ dev: AudioObjectID) -> Bool {
    dev != 0 && ((try? readValue(dev, kAudioDevicePropertyDeviceIsAlive, UInt32(0))) ?? 0) != 0
}

func deviceRunning(_ dev: AudioObjectID) -> Bool {
    dev != 0 && ((try? readValue(dev, kAudioDevicePropertyDeviceIsRunning, UInt32(0))) ?? 0) != 0
}

/// How a tap was made: a native tap of one device's first output stream (its own channels, unmixed), or a
/// stereo mixdown when the source's device is unknown or several (labelled with what it folded).
struct TapPlan {
    /// One tap per output stream of the tapped device (native, as SoundSource's ACPCATapNode does), else one mixdown tap.
    let taps: [AudioObjectID]
    let uuids: [UUID]
    let tapWidths: [Int]            // channels of each tap, in tap-list (= ring channel) order
    let tapStreams: [Int]           // the device output stream each tap reads (mixdown: [0])
    var uuid: UUID { uuids[0] }
    let rate: Double
    let channels: Int
    let interleaved: Bool
    let clock: AudioObjectID        // aggregate main device: the tapped device, or the default output (mixdown)
    let mode: String                // "native" | "stereo_mixdown"
    let deviceName: String
    let downmixedFrom: Int?         // source channel count a mixdown folded to 2 (nil: no fold)
    let downmixBasis: String?
    let channelsDropped: Int        // channels of the tapped device in no tapped stream (a stream whose tap failed)
    var muteBehavior = "unmuted"    // read back from the first tap's description
    /// A mixdown made only because the process did no output IO yet (its device unknown). Its ring holds only
    /// quiet fill, and the tap is rebuilt natively once the process starts IO (see TapStream.processIOStarted).
    var provisional = false
    var upmixedFrom: Int? = nil     // a 1-channel output folded up to the 2-channel mixdown
}

/// A tap's aggregate IOProc only fires while a tapped process does audio IO (measured 2026-11-29: an idle
/// process's aggregate stays alive with IsRunning 0 and never calls back). So a quiet source keeps its
/// timeline by a wall-clock zero fill, and `stalled` means the aggregate or its clock device died, the format
/// changed, or it is running yet has not called back for `stallSeconds`.
public final class TapStream: CaptureStream {
    /// Replaced only when a provisional mixdown (quiet fill only) is rebuilt natively at another rate/width.
    private let ringBox: OSAllocatedUnfairLock<Ring>
    public var ring: Ring { ringBox.withLock { $0 } }
    public let kind: String
    public let system: Bool
    public let mute: Bool
    private let byBundle: Bool
    /// Re-resolves the source (app name / bundle id / pid) for a rebuild, so it never reuses stale pids.
    private let resolve: () throws -> [AudioProcess]
    private var _processes: [AudioProcess]
    private var plan: TapPlan
    private var aggID = AudioObjectID(0)
    private var procID: AudioDeviceIOProcID?
    private var running = false
    private var stopped = false  // stop() was called: never stalled, never rebuilt
    private var startedUnix = nowUnix()
    private var driftCompensation = true
    private var clockRateAtBuild = 0.0
    private var tapRateAtBuild = 0.0
    private var clockWasDefault = false
    private var latencyS = 0.0
    private var _rebuilds = 0
    private var _wantsRebuild = false
    private var listeners: [PropertyListener] = []
    private var defaultListener: PropertyListener?
    private var provisionalGate: OSAllocatedUnfairLock<(open: Bool, asked: Bool)>?
    private var ioStartUnix: Double?  // a provisional tap's process started IO here (presentation time)
    private let lock = NSLock()
    /// The ring's single writer: every IOProc (across rebuilds) and the quiet-fill timer run here.
    private let queue: DispatchQueue
    private let events = DispatchQueue(label: "earshot.tap.events")
    private var timer: DispatchSourceTimer?
    private let lastCallback = OSAllocatedUnfairLock(initialState: 0.0)
    /// The quiet timer's last sight of the aggregate not running (no tapped process doing IO).
    private let lastIdle = OSAllocatedUnfairLock(initialState: 0.0)
    static let quietAfter = 0.3, quietMargin = 0.1
    /// After a provisional tap's process starts IO, how long to wait for Core Audio to report its output device
    /// before keeping the (labelled) mixdown instead of dropping its audio.
    static let deviceReportTries = 100, deviceReportStep = 0.01

    public convenience init(processes: [AudioProcess], system: Bool, mute: Bool, ringSeconds: Double,
                            byBundle: Bool = false) throws {
        try self.init(system: system, mute: mute, ringSeconds: ringSeconds, byBundle: byBundle, resolve: { processes })
    }

    /// `resolve` returns the processes to tap now (called at open and again on each rebuild).
    /// `byBundle`: also tap later processes of the same bundle ids (app: sources only; a pid: source stays that pid).
    public init(system: Bool, mute: Bool, ringSeconds: Double, byBundle: Bool = false,
                resolve: @escaping () throws -> [AudioProcess]) throws {
        self.system = system
        self.mute = mute
        self.byBundle = byBundle
        self.resolve = resolve
        kind = system ? "system" : "app"
        _processes = try resolve()  // system: the processes to exclude
        let p = try TapStream.makeTap(_processes, system, mute, byBundle)
        plan = p
        let r = Ring(channels: p.channels, rate: p.rate, seconds: ringSeconds)
        ringBox = OSAllocatedUnfairLock(initialState: r)
        queue = DispatchQueue(label: "earshot.tap.\(p.uuid.uuidString.prefix(8).lowercased())", qos: .userInteractive)
        do { try build(p, into: r) } catch { destroyTaps(p.taps); throw error }
        defaultListener = PropertyListener(AudioObjectID(kAudioObjectSystemObject), kAudioHardwarePropertyDefaultOutputDevice,
                                           queue: events) { [weak self] in self?.defaultOutputChanged() }
        startQuietTimer()
    }

    public var processes: [AudioProcess] { lock.withLock { _processes } }
    /// An app: source (re-resolved by name / bundle id), as opposed to system or one fixed pid.
    public var followsApp: Bool { !system && byBundle }
    /// system: always. app/pid: some tapped process still exists.
    public var sourceAlive: Bool { system || processes.contains { pidAlive($0.pid) } }
    public var rebuilds: Int { lock.withLock { _rebuilds } }
    /// Periodic reconcile: the source now resolves to a process this tap does not hold (a relaunch or a new helper the
    /// exit check cannot see while an old pid lives; for system-except: a relaunched excluded app). Gone pids alone
    /// return false: a dead process outputs nothing, and the all-exited case is the sweeper's.
    public var resolvesToNewProcesses: Bool {
        guard let now = try? resolve() else { return false }
        let held = Set(processes.map { $0.pid })
        return now.contains { !held.contains($0.pid) }
    }
    /// The device a native tap reads (its clock); a mixdown's clock device.
    public var tappedDevice: AudioObjectID { lock.withLock { plan.clock } }
    /// The default output changed under a tap clocked by it: rebuild onto the new one.
    /// Also a native `system` tap once a process plays to another device than the default output: the rebuild makes
    /// it the global stereo mixdown (labelled), since the device tap would never hear that process.
    public var wantsRebuild: Bool {
        let (w, native, procs, dev) = lock.withLock { (_wantsRebuild, system && running && plan.mode == "native", _processes, plan.clock) }
        return w || (native && !TapStream.systemMissedNow(excluding: procs, tapped: dev).isEmpty)
    }

    /// Bundle ids to widen a process tap to, or nil to tap exactly the given processes.
    /// Only for a by-bundle (app:) source whose every process has a bundle id: a pid: source never widens,
    /// so a muted pid tap cannot mute other processes (another Chrome window, the owner's browser) of that bundle.
    static func tapBundleIDs(_ procs: [AudioProcess], byBundle: Bool) -> [String]? {
        // A responsible-pid helper (e.g. com.apple.WebKit.GPU) is shared by other apps: widening to its bundle
        // would tap them too, so such a match taps exact processes only.
        guard byBundle, !procs.isEmpty, procs.allSatisfy({ !$0.bundleID.isEmpty && $0.responsibleFor == nil }) else { return nil }
        return Array(Set(procs.map { $0.bundleID })).sorted()
    }

    /// The device to tap natively: system = the default output; a process = its one output device, if it has
    /// exactly one (nil while it does no IO, or plays to several: then a labelled stereo mixdown).
    static func nativeTarget(_ procs: [AudioProcess], system: Bool) -> (AudioObjectID?, [AudioObjectID]) {
        let defOut = defaultDevice(input: false)
        if system { return (defOut == 0 ? nil : defOut, [defOut]) }
        let devs = outputDevices(procs)
        return (devs.count == 1 ? devs[0] : nil, devs)
    }

    /// What a native tap of `tapped` would miss: each playing process (not excluded) with the other output devices
    /// it plays to. A device tap hears only that device's mix: a tone played into BlackHole 16ch read peak
    /// 0.000 on a native `system` tap of the (idle) AirPods while its own pid tap read 0.300 (measured 2026-11-30).
    static func systemMissed(_ playing: [(pid: pid_t, devices: [AudioObjectID])], tapped: AudioObjectID,
                             excluded: Set<pid_t>) -> [(pid: pid_t, devices: [AudioObjectID])] {
        playing.compactMap { p in
            let other = p.devices.filter { $0 != tapped }
            return excluded.contains(p.pid) || other.isEmpty ? nil : (p.pid, other)
        }
    }

    /// systemMissed now, over devices with output streams, minus earshot's private aggregates (ours or another
    /// daemon's). Not filtered by the device list: afplay to the default "AirPods Max 2" (Bluetooth) played into a
    /// hidden "AirPods Max USB Audio" device that list omits, and the native tap of the default read zeros (measured).
    static func playingNow() -> [(pid: pid_t, devices: [AudioObjectID])] {
        ((try? listProcesses()) ?? []).filter { $0.playing }.map {
            (pid: $0.pid, devices: outputDevices([$0]).filter { !(readString($0, kAudioObjectPropertyName) ?? "").hasPrefix("earshot-") }) }
    }

    static func systemMissedNow(excluding procs: [AudioProcess], tapped: AudioObjectID) -> [(pid: pid_t, devices: [AudioObjectID])] {
        systemMissed(playingNow(), tapped: tapped, excluded: Set(procs.map { $0.pid } + [getpid()]))
    }

    /// The one device a native `system` tap can read: the default output while every playing process plays there,
    /// else the single other device they all play to (all into a hidden USB device, say), else nil (a global mixdown).
    static func systemTarget(_ playing: [(pid: pid_t, devices: [AudioObjectID])], defaultOutput: AudioObjectID,
                             excluded: Set<pid_t>) -> AudioObjectID? {
        let missed = systemMissed(playing, tapped: defaultOutput, excluded: excluded)
        guard let dev = missed.first?.devices.first else { return defaultOutput }
        return systemMissed(playing, tapped: dev, excluded: excluded).isEmpty ? dev : nil
    }

    static func systemTargetNow(excluding procs: [AudioProcess]) -> AudioObjectID? {
        systemTarget(playingNow(), defaultOutput: defaultDevice(input: false), excluded: Set(procs.map { $0.pid } + [getpid()]))
    }

    static func describeMissed(_ m: [(pid: pid_t, devices: [AudioObjectID])]) -> String {
        m.map { "pid \($0.pid) -> " + $0.devices.map { readString($0, kAudioObjectPropertyName) ?? "?" }.joined(separator: ", ") }
            .joined(separator: "; ")
    }

    /// The devices the processes play to now. Only devices with output streams: the HAL's per-process device
    /// list can also name an input device, which must not end a provisional tap's wait.
    /// The clock for a mixdown of a process that plays to `devices`: a non-Bluetooth device at the highest nominal
    /// rate (Bluetooth clocks drift and switch rate with the A2DP/HFP profile), the default output on a tie.
    static func mixdownClock(_ devices: [AudioObjectID], defaultOutput: AudioObjectID,
                             rate: (AudioObjectID) -> Double = nominalRate,
                             bluetooth: (AudioObjectID) -> Bool = isBluetooth) -> AudioObjectID {
        devices.max { a, b in
            let ka = (!bluetooth(a), rate(a), a == defaultOutput), kb = (!bluetooth(b), rate(b), b == defaultOutput)
            return ka.0 != kb.0 ? !ka.0 : (ka.1 != kb.1 ? ka.1 < kb.1 : (!ka.2 && kb.2))
        } ?? defaultOutput
    }

    static func outputDevices(_ procs: [AudioProcess]) -> [AudioObjectID] {
        Array(Set(procs.flatMap { processOutputDevices($0.object) }))
            .filter { !streamChannels($0, kAudioObjectPropertyScopeOutput).isEmpty }
    }

    private static func makeTap(_ procs: [AudioProcess], _ system: Bool, _ mute: Bool, _ byBundle: Bool) throws -> TapPlan {
        // system: native only on a device every playing process plays to (see systemTarget), else a global mixdown.
        let sysDev = system ? TapStream.systemTargetNow(excluding: procs) : nil
        let missed = system && sysDev == nil ? TapStream.systemMissedNow(excluding: procs, tapped: defaultDevice(input: false)) : []
        let (target, seen) = !system ? nativeTarget(procs, system: false)
            : (sysDev, sysDev.map { [$0] } ?? Array(Set([defaultDevice(input: false)] + missed.flatMap { $0.devices })))
        var nativeError: String?
        let ids = procs.map { $0.object }  // system: the processes to EXCLUDE
        if let dev = target, let uid = readString(dev, kAudioDevicePropertyDeviceUID) {
            let widths = streamChannels(dev, kAudioObjectPropertyScopeOutput)
            if !widths.isEmpty {
                // One tap per output stream, so a multi-stream device drops no channels.
                let descs = widths.indices.map { s in
                    system ? CATapDescription(excludingProcesses: ids, deviceUID: uid, stream: UInt(s))
                           : CATapDescription(processes: ids, deviceUID: uid, stream: UInt(s))
                }
                do {
                    return try create(descs, procs, system, mute, byBundle, clock: dev, mode: "native",
                                      downmixedFrom: nil, basis: nil, deviceWidths: widths)
                } catch { nativeError = "\(error)" }
            }
        }
        let defOut = defaultDevice(input: false)
        guard defOut != 0 else { throw CaptureError("no default output device") }
        let desc = system ? CATapDescription(stereoGlobalTapButExcludeProcesses: ids)
                          : CATapDescription(stereoMixdownOfProcesses: ids)
        // What the mixdown folds: the process's own output devices when known, else the default output (assumed).
        let known = seen.filter { $0 != 0 }
        let src = known.isEmpty ? [defOut] : known
        let from = src.map { streamChannels($0, kAudioObjectPropertyScopeOutput).reduce(0, +) }.max() ?? 0
        let names = src.map { readString($0, kAudioObjectPropertyName) ?? "?" }.joined(separator: ", ")
        let provisional = !system && known.isEmpty
        var basis = provisional ? "the process does no output IO yet: assumed the default output (\(names)); rebuilt natively once it plays"
                                : !missed.isEmpty ? "system: process(es) play to devices other than the default output (\(TapStream.describeMissed(missed))), which a native tap of the default output does not hear: a global stereo mixdown of every process on every device (\(names))"
                                : (known.count > 1 ? "the process plays to \(known.count) devices (\(names))" : "device \(names)")
        if let nativeError { basis += "; native tap failed: \(nativeError)" }
        // Clock the mixdown by one of the process's own devices, not a default output it may not even use: a
        // Bluetooth output in call mode (24 kHz) as clock lost the tone a tab played into BlackHole 16ch (measured).
        let clock = known.isEmpty ? defOut : TapStream.mixdownClock(known, defaultOutput: defOut)
        var p = try create([desc], procs, system, mute, byBundle, clock: clock, mode: "stereo_mixdown",
                           downmixedFrom: from > 2 ? from : nil, basis: basis, deviceWidths: nil)
        p.provisional = provisional
        if from == 1 { p.upmixedFrom = 1 }
        return p
    }

    /// Creates one tap per description (native: one per device output stream, in stream order). Stream 0 must work;
    /// a later stream whose tap fails or differs in rate/layout is left out and counted in channelsDropped.
    /// `deviceWidths`: the device's output stream widths (native), nil for a mixdown.
    private static func create(_ descs: [CATapDescription], _ procs: [AudioProcess], _ system: Bool, _ mute: Bool,
                               _ byBundle: Bool, clock: AudioObjectID, mode: String, downmixedFrom: Int?,
                               basis: String?, deviceWidths: [Int]?) throws -> TapPlan {
        var taps: [AudioObjectID] = [], uuids: [UUID] = [], widths: [Int] = [], streams: [Int] = []
        var rate = 0.0, interleaved = true
        for (s, desc) in descs.enumerated() {
            desc.uuid = UUID()
            desc.isPrivate = true
            // mutedWhenTapped (Chorus): the source is silent only while earshot reads the tap, so a crashed or
            // stopped daemon cannot leave an app muted.
            desc.muteBehavior = mute ? .mutedWhenTapped : .unmuted
            // system (exclusive) taps: these are the bundles to exclude; app: taps: the bundles to tap.
            if #available(macOS 26, *), let ids = tapBundleIDs(procs, byBundle: byBundle) {
                desc.bundleIDs = ids
                desc.isProcessRestoreEnabled = true
            }
            var tap = AudioObjectID(kAudioObjectUnknown)
            do {
                try check(AudioHardwareCreateProcessTap(desc, &tap), "AudioHardwareCreateProcessTap (stream \(s))")
                let asbd = try readValue(tap, kAudioTapPropertyFormat, AudioStreamBasicDescription())
                guard asbd.mFormatID == kAudioFormatLinearPCM, asbd.mFormatFlags & kAudioFormatFlagIsFloat != 0,
                      asbd.mBitsPerChannel == 32, asbd.mSampleRate > 0, asbd.mChannelsPerFrame > 0 else {
                    throw CaptureError("unexpected tap format \(asbd)")
                }
                let il = asbd.mFormatFlags & kAudioFormatFlagIsNonInterleaved == 0
                if taps.isEmpty { rate = asbd.mSampleRate; interleaved = il }
                else if asbd.mSampleRate != rate || il != interleaved {
                    throw CaptureError("stream \(s) tap is \(asbd.mSampleRate) Hz, stream 0 \(rate) Hz")
                }
                taps.append(tap); uuids.append(desc.uuid); widths.append(Int(asbd.mChannelsPerFrame)); streams.append(s)
            } catch {
                if tap != 0 { AudioHardwareDestroyProcessTap(tap) }
                if taps.isEmpty { throw error }
                FileHandle.standardError.write("earshot: output stream \(s) not tapped: \(error)\n".data(using: .utf8)!)
            }
        }
        let dropped = deviceWidths.map { $0.reduce(0, +) - widths.reduce(0, +) } ?? 0
        // The aggregate runs on its clock device and resamples its taps to that rate: a stereo mixdown tap reports
        // 48 kHz while its 44.1 kHz Loopback clock delivered 44100 frames/s (measured 2026-12-08), so the ring
        // takes the clock's rate, never the tap's.
        let clockRate = nominalRate(clock)
        var p = TapPlan(taps: taps, uuids: uuids, tapWidths: widths, tapStreams: streams, rate: clockRate > 0 ? clockRate : rate,
                        channels: widths.reduce(0, +), interleaved: interleaved, clock: clock, mode: mode,
                        deviceName: readString(clock, kAudioObjectPropertyName) ?? "?", downmixedFrom: downmixedFrom,
                        downmixBasis: basis, channelsDropped: max(0, dropped))
        p.muteBehavior = muteBehaviorName(tapMuteBehavior(taps[0]))
        return p
    }

    /// Where the taps sit in an aggregate's input buffer list: the LAST buffers, in tap-list order (interleaved: one
    /// buffer of `widths[k]` channels per tap; non-interleaved: one mono buffer per channel). Returns the index of the
    /// first tap buffer, or nil if no run of buffers matches. Searched from the end, since a duplex clock device's own
    /// input streams come first. `channels(i)` is buffer i's channel count (-1: no data). Runs in the IOProc: no allocation.
    static func tapBufferStart(count: Int, channels: (Int) -> Int, widths: [Int], interleaved: Bool) -> Int? {
        if !interleaved {
            var n = 0
            for w in widths { n += w }
            return count >= n ? count - n : nil
        }
        let k = widths.count
        guard k > 0 else { return nil }
        var end = count
        while end >= k {
            var ok = true
            for j in 0..<k where channels(end - k + j) != widths[j] { ok = false; break }
            if ok { return end - k }
            end -= 1
        }
        return nil
    }

    /// Copies the taps' buffers (the last ones of the aggregate's input, see tapBufferStart) into the ring's channels in
    /// tap order: stream k fills ring channels [offset_k, offset_k + widths[k]). nil if the buffers do not match.
    /// Runs in the IOProc: copies only.
    static func writeTaps(_ abl: UnsafeMutableAudioBufferListPointer, widths: [Int], interleaved: Bool, into ring: Ring) -> Int? {
        if interleaved {
            guard let first = tapBufferStart(count: abl.count, channels: {
                abl[$0].mData == nil ? -1 : Int(abl[$0].mNumberChannels) }, widths: widths, interleaved: true) else { return nil }
            let frames = Int(abl[first].mDataByteSize) / (4 * widths[0])
            var off = 0
            for k in 0..<widths.count {
                let b = abl[first + k]
                ring.writeInterleaved(b.mData!.assumingMemoryBound(to: Float.self), srcChannels: widths[k],
                                      channelOffset: off, frames: min(frames, Int(b.mDataByteSize) / (4 * widths[k])))
                off += widths[k]
            }
            return frames
        }
        guard let first = tapBufferStart(count: abl.count, channels: { _ in 1 }, widths: widths, interleaved: false) else { return nil }
        let frames = Int(abl[first].mDataByteSize) / 4
        for c in 0..<(abl.count - first) {
            guard let p = abl[first + c].mData else { continue }
            ring.writeInterleaved(p.assumingMemoryBound(to: Float.self), srcChannels: 1, channelOffset: c,
                                  frames: min(frames, Int(abl[first + c].mDataByteSize) / 4))
        }
        return frames
    }

    /// Ring channel offset of each tap (stream k's channels start here): the channel labels per stream.
    static func tapChannelOffsets(_ widths: [Int]) -> [Int] {
        var off = 0
        return widths.map { w in defer { off += w }; return off }
    }

    private func build(_ p: TapPlan, into ring: Ring) throws {
        guard let clockUID = readString(p.clock, kAudioDevicePropertyDeviceUID) else {
            throw CaptureError("clock device has no UID")
        }
        let transport = transportName((try? readValue(p.clock, kAudioDevicePropertyTransportType, UInt32(0))) ?? 0)
        // FineTune finding: drift compensation ON with Bluetooth/virtual clocks crackles (~every 0.7 s).
        let drift = !(transport == "bluetooth" || transport == "virtual")
        let short = String(p.uuid.uuidString.prefix(8)).lowercased()
        let aggDesc: [String: Any] = [
            kAudioAggregateDeviceNameKey: "earshot-tap-\(short)",
            kAudioAggregateDeviceUIDKey: "earshot-tap-\(p.uuid.uuidString)",
            kAudioAggregateDeviceMainSubDeviceKey: clockUID,
            kAudioAggregateDeviceIsPrivateKey: true,
            kAudioAggregateDeviceIsStackedKey: false,
            kAudioAggregateDeviceTapAutoStartKey: true,
            kAudioAggregateDeviceSubDeviceListKey: [[kAudioSubDeviceUIDKey: clockUID]],
            kAudioAggregateDeviceTapListKey: p.uuids.map { [kAudioSubTapDriftCompensationKey: drift,
                                                            kAudioSubTapUIDKey: $0.uuidString] as [String: Any] },
        ]
        var agg = AudioObjectID(kAudioObjectUnknown)
        try check(AudioHardwareCreateAggregateDevice(aggDesc as CFDictionary, &agg), "AudioHardwareCreateAggregateDevice")
        let clockRate = nominalRate(p.clock)
        let latency = Double(deviceLatencyFrames(p.clock, input: false)) / (clockRate > 0 ? clockRate : p.rate)
        let lastCallback = self.lastCallback
        let (interleaved, widths) = (p.interleaved, p.tapWidths)
        // A provisional tap drops what it hears (the mixdown would read wrong on a multichannel device) and asks
        // for the native rebuild at its first callback; `gate` opens if the process's device is never reported.
        let gate = OSAllocatedUnfairLock(initialState: (open: !p.provisional, asked: false))
        provisionalGate = gate
        var proc: AudioDeviceIOProcID?
        let st = AudioDeviceCreateIOProcIDWithBlock(&proc, agg, queue) { [weak self] _, inData, inTime, _, _ in
            lastCallback.withLock { $0 = nowUnix() }
            let g = gate.withLock { g -> (open: Bool, ask: Bool) in let ask = !g.open && !g.asked; g.asked = true; return (g.open, ask) }
            if !g.open {
                if g.ask {
                    let t = inTime.pointee
                    let at = (t.mFlags.contains(.hostTimeValid) ? unixTime(ofHostTime: t.mHostTime) : nowUnix()) + latency
                    self?.events.async { self?.processIOStarted(atUnix: at, tries: 0) }
                }
                return
            }
            let abl = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: inData))
            guard let frames = TapStream.writeTaps(abl, widths: widths, interleaved: interleaved, into: ring) else { return }
            let t = inTime.pointee
            let unix = (t.mFlags.contains(.hostTimeValid) ? unixTime(ofHostTime: t.mHostTime) : nowUnix()) + latency
            ring.commit(frames: frames, sampleTime: t.mFlags.contains(.sampleTimeValid) ? t.mSampleTime : nil, unix: unix,
                        hostSeconds: t.mFlags.contains(.hostTimeValid) ? hostSeconds(t.mHostTime) : nil)
        }
        guard st == noErr, let proc else {
            AudioHardwareDestroyAggregateDevice(agg)
            throw CaptureError("AudioDeviceCreateIOProcIDWithBlock failed (OSStatus \(st))")
        }
        useOnlyLastInputStreams(agg, proc, onCount: interleaved ? widths.count : p.channels)
        let ss = AudioDeviceStart(agg, proc)
        if ss != noErr {
            destroyAggregate(agg, proc, [])
            throw CaptureError("AudioDeviceStart failed (OSStatus \(ss))")
        }
        plan = p; aggID = agg; procID = proc
        driftCompensation = drift
        clockRateAtBuild = clockRate
        tapRateAtBuild = (try? readValue(p.taps[0], kAudioTapPropertyFormat, AudioStreamBasicDescription()))?.mSampleRate ?? 0
        clockWasDefault = p.clock == defaultDevice(input: false)
        latencyS = latency
        startedUnix = nowUnix()
        running = true
        // A rate or format change under a running tap would put frames of the new rate into a ring labelled
        // with the old one: stop publishing there, with the reason, and let a rebuild decide.
        listeners = [
            PropertyListener(p.clock, kAudioDevicePropertyNominalSampleRate, queue: events) { [weak self] in self?.formatChanged() },
        ].compactMap { $0 } + p.taps.compactMap {
            PropertyListener($0, kAudioTapPropertyFormat, queue: events) { [weak self] in self?.formatChanged() }
        }
        // A provisional tap also listens for the process starting output IO, often before its first sample.
        if p.provisional {
            for proc in _processes {
                for (sel, scope) in [(kAudioProcessPropertyDevices, kAudioObjectPropertyScopeOutput),
                                     (kAudioProcessPropertyIsRunningOutput, kAudioObjectPropertyScopeGlobal)] {
                    if let l = PropertyListener(proc.object, sel, scope: scope, queue: events, { [weak self] in
                        self?.processIOStarted(atUnix: nil, tries: nil) }) { listeners.append(l) }
                }
            }
        }
    }

    /// A provisional tap's process started output IO (`atUnix`: its first callback's presentation time). Rebuild
    /// natively as soon as Core Audio reports the process's output device. `tries` counts the first callback's retry
    /// chain on the 10 ms step; nil is a property listener, which only tries now (the chain owns the deadline).
    /// Events queue.
    private func processIOStarted(atUnix: Double?, tries: Int?) {
        let (prov, run, done, gate) = lock.withLock { (plan.provisional, running, stopped, provisionalGate) }
        guard prov, run, !done else { return }
        if let at = atUnix { lock.withLock { if ioStartUnix == nil { ioStartUnix = at } } }
        var failure: String?
        if !TapStream.outputDevices(processes).isEmpty {
            do { try rebuild(); return } catch { failure = (error as? CaptureError)?.message ?? "\(error)" }
        }
        switch TapStream.ioStartStep(tries: tries, failure: failure) {
        case .wait:
            return
        case .retry:
            events.asyncAfter(deadline: .now() + TapStream.deviceReportStep) { [weak self] in
                self?.processIOStarted(atUnix: nil, tries: (tries ?? 0) + 1) }
        case .daemon:
            FileHandle.standardError.write("earshot: native rebuild after IO start failed: \(failure ?? "")\n".data(using: .utf8)!)
            lock.withLock { _wantsRebuild = true }  // the daemon retries with backoff and reports rebuild_error
        case .keepMixdown:
            if let failure { FileHandle.standardError.write("earshot: native rebuild after IO start failed: \(failure)\n".data(using: .utf8)!) }
            guard lock.withLock({ ioStartUnix != nil }) else { return }
            // IO runs but its device is never reported (or never resolves to a native tap): keep the stereo mixdown
            // (labelled) rather than drop audio. The daemon would refuse a provisional rebuild forever: silence.
            lock.withLock {
                plan = TapPlan(taps: plan.taps, uuids: plan.uuids, tapWidths: plan.tapWidths, tapStreams: plan.tapStreams, rate: plan.rate, channels: plan.channels, interleaved: plan.interleaved,
                               clock: plan.clock, mode: plan.mode, deviceName: plan.deviceName, downmixedFrom: plan.downmixedFrom,
                               downmixBasis: "the process plays but Core Audio does not report its output device: assumed the default output (\(plan.deviceName))",
                               channelsDropped: plan.channelsDropped, muteBehavior: plan.muteBehavior, provisional: false,
                               upmixedFrom: plan.upmixedFrom)
                ioStartUnix = nil  // no longer provisional: a later rebuild must not be refused on this IO start
            }
            ring.resetSampleClock(cause: "the process started output IO; its device is not reported, so the stereo mixdown records from here")
            gate?.withLock { $0.open = true }
        }
    }

    enum IOStartStep: Equatable { case wait, retry, daemon, keepMixdown }

    /// What a provisional tap does after its process started IO and no native rebuild happened (`failure`: why the
    /// rebuild threw; nil: the device is not reported yet). A listener (`tries` nil) waits for the retry chain; the
    /// chain retries until `deviceReportTries`, then a refused (still provisional) rebuild keeps the labelled mixdown
    /// and any other failure goes to the daemon's backoff.
    static func ioStartStep(tries: Int?, failure: String?) -> IOStartStep {
        guard let tries else { return .wait }
        if tries < deviceReportTries { return .retry }
        if let failure, failure != provisionalAfterIO(planProvisional: true, ioStarted: true) { return .daemon }
        return .keepMixdown
    }

    private func formatChanged() {
        let (p, built, lat, run) = lock.withLock { (plan, clockRateAtBuild, latencyS, running) }
        guard run else { return }
        let clockRate = nominalRate(p.clock)
        let fmts = p.taps.map { try? readValue($0, kAudioTapPropertyFormat, AudioStreamBasicDescription()) }
        let tapRate = fmts.first??.mSampleRate ?? 0
        let tapCh = fmts.reduce(0) { $0 + Int($1?.mChannelsPerFrame ?? 0) }
        // The ring runs at the clock's rate (see create); the tap's own format rate may differ (a mixdown) and is
        // judged against its rate at build.
        guard clockRate != built || clockRate != ring.rate || tapRate != tapRateAtBuild || tapCh != ring.channels else { return }
        ring.stall(reason: "format changed: clock \(p.deviceName) \(built) -> \(clockRate) Hz, tap \(tapRate) Hz x\(tapCh); ring is \(ring.rate) Hz x\(ring.channels)",
                   atUnix: nowUnix() + lat)
    }

    private func defaultOutputChanged() {
        // A provisional tap is not moved: it is rebuilt natively when its process starts IO, and a rebuild near that
        // moment can hold the process's IO start (see noCallbackStall).
        lock.withLock { if running && clockWasDefault && !plan.provisional && plan.clock != defaultDevice(input: false) { _wantsRebuild = true } }
    }

    /// Every 0.25 s: while the aggregate is alive but not running (no tapped process is doing IO), write zeros (on
    /// the writer queue) up to now - quietMargin, so snapshots of a quiet source are silence, not holes.
    private func startQuietTimer() {
        // The HAL reads run off the IOProc queue: Core Audio's IO thread holds the aggregate's IO-context mutex while
        // it dispatch_syncs the IOProc onto `queue`, so a property read of that aggregate ON `queue` deadlocked the
        // daemon (sampled 2026-11-30 after a system rebuild: every HAL call waited on that mutex).
        let t = DispatchSource.makeTimerSource(queue: DispatchQueue(label: "earshot.tap.quiet"))
        t.schedule(deadline: .now() + 0.25, repeating: 0.25, leeway: .milliseconds(50))
        t.setEventHandler { [weak self] in
            guard let self, self.lock.try() else { return }  // a rebuild in progress: next tick
            let (run, agg, clock, built, lat) = (self.running, self.aggID, self.plan.clock, self.startedUnix, self.latencyS)
            self.lock.unlock()
            let now = nowUnix()
            guard run else { return }
            let idle = !deviceRunning(agg)
            if idle { self.lastIdle.withLock { $0 = now } }
            guard idle, now - max(built, self.lastCallback.withLock { $0 }) > TapStream.quietAfter,
                  deviceAlive(agg), deviceAlive(clock) else { return }
            self.queue.async {
                // A callback since the check is real audio: never fill zeros after it.
                let fillNow = nowUnix()  // not the tick's `now`: the HAL reads above can take a second under load
                guard fillNow - self.lastCallback.withLock({ $0 }) > TapStream.quietAfter else { return }
                self.ring.fillQuiet(toUnix: fillNow + lat - TapStream.quietMargin, fromUnix: built + lat)
            }
        }
        t.resume()
        timer = t
    }

    public var stalled: Bool {
        let (run, done, agg, clock, built) = lock.withLock { (running, stopped, aggID, plan.clock, startedUnix) }
        if done { return false }
        if !run { return true }  // a failed rebuild left no aggregate
        if ring.stats.stallReason != nil { return true }
        if !deviceAlive(agg) || !deviceAlive(clock) { return true }
        return deviceRunning(agg) && TapStream.noCallbackStall(now: nowUnix(), built: built, lastCallback: lastCallback.withLock { $0 },
                                                               lastIdle: lastIdle.withLock { $0 })
    }

    /// A running aggregate is stalled when it has not called back for `stallSeconds` since it was built, last called
    /// back, or last seen idle. An idle tap's aggregate starts running only when the process starts IO, and its first
    /// callback can take a while (a Bluetooth clock waking): measured from the build, an idle tap read as stalled the
    /// moment its process started IO, and the daemon's rebuild in that moment held the process's IO start for 13 s.
    static func noCallbackStall(now: Double, built: Double, lastCallback: Double, lastIdle: Double) -> Bool {
        now - max(built, lastCallback, lastIdle) > stallSeconds
    }

    private func teardown() {
        listeners.forEach { $0.remove() }
        listeners = []
        destroyAggregate(aggID, procID, running || aggID != 0 ? plan.taps : [])
        running = false; aggID = 0; procID = nil
    }

    /// Tear down and build a new tap + aggregate (on the source's current device / default output), into the
    /// SAME ring. The source is resolved again (app name / bundle id re-matched), never the old pid list.
    public func rebuild() throws {
        try lock.withLock {
            // Resolve first: a source that cannot be found now (app not running) keeps the current tap,
            // which on macOS 26 may follow the app's relaunch by itself.
            let procs = try resolve()
            // The new tap before anything is torn down: a format check that fails must not leave a dead stream.
            let p = try TapStream.makeTap(procs, system, mute, byBundle)
            if let why = TapStream.provisionalAfterIO(planProvisional: p.provisional, ioStarted: ioStartUnix != nil) {
                destroyTaps(p.taps)
                throw CaptureError(why)  // the caller retries; a provisional-for-provisional swap would count a rebuild that is not native
            }
            let old = ring
            let st = old.stats
            if plan.provisional && st.quietFrames >= Double(st.total) {
                // The old ring holds only quiet fill (the process did no IO): a new ring in the native format, the
                // quiet span carried over, the new tap running before the old one goes (a muted source stays muted).
                // A provisional tap rebuilt into a ring that holds real audio (an app that restarted) takes the
                // format-checked path below instead: that audio is never thrown away.
                let target = Ring(channels: p.channels, rate: p.rate, seconds: old.seconds)
                let until = ioStartUnix ?? (nowUnix() + latencyS - TapStream.quietMargin)
                let o = old.available()
                if o.total > o.oldest, let from = old.unix(ofFrame: o.oldest) {
                    queue.sync { target.fillQuiet(toUnix: until, fromUnix: from) }
                }
                // IO already started: the span until the native tap's first callback is lost, a labelled reanchor.
                // Otherwise (a listener saw the device first) the quiet timeline simply continues.
                let t0 = nowUnix()
                if let io = ioStartUnix {
                    target.resetSampleClock(cause: "tap rebuilt natively on \(p.deviceName) (\(p.mode)) when the process started output IO at \(String(format: "%.3f", io)): its audio until the native tap's first callback is not captured")
                }
                let was = (aggID, procID, plan.taps, listeners, provisionalGate)
                listeners = []
                do { try build(p, into: target) } catch { listeners = was.3; provisionalGate = was.4; destroyTaps(p.taps); throw error }
                was.3.forEach { $0.remove() }
                destroyAggregate(was.0, was.1, was.2)
                ringBox.withLock { $0 = target }
                if ioStartUnix == nil, was.4?.withLock({ $0.asked }) == true {
                    // The process started IO while the native tap was being built: some audio may be missing there.
                    target.addMark(fromUnix: t0 + latencyS, toUnix: nowUnix() + latencyS, kind: "reanchor",
                                   cause: "the process started output IO during the native rebuild: audio in this span may be missing")
                }
                FileHandle.standardError.write("earshot: provisional tap rebuilt as \(p.mode) on \(p.deviceName) (\(p.channels) ch) in \(Int((nowUnix() - t0) * 1000)) ms\(ioStartUnix.map { String(format: ", %.0f ms after its IO started", (nowUnix() - $0) * 1000) } ?? ", before its IO started")\n".data(using: .utf8)!)
            } else {
                if let why = TapStream.rebuildMismatch(rate: p.rate, channels: p.channels, device: p.deviceName, ring: old) {
                    destroyTaps(p.taps)
                    // Stop here, labelled: the old tap no longer hears the source, and a live-looking ring would lie.
                    teardown()
                    old.stall(reason: why, atUnix: nowUnix() + latencyS)
                    _wantsRebuild = false
                    throw CaptureError(why)
                }
                teardown()
                old.resetSampleClock(cause: "tap rebuilt on \(p.deviceName)")  // the new aggregate's sample clock starts over
                do { try build(p, into: old) } catch { destroyTaps(p.taps); throw error }
                if old.stats.stallReason != nil { old.clearStall(cause: "tap rebuilt on \(p.deviceName) after a stall") }
            }
            _wantsRebuild = false
            ioStartUnix = nil  // an IO start belongs to the tap it was seen on: a stale one would refuse later rebuilds
            _processes = procs
            _rebuilds += 1
        }
    }

    /// A rebuild after the process's IO started must land native: makeTap re-reads the process's devices, and under
    /// load that read can come back empty (a provisional mixdown again). Swapping to it would count a second rebuild.
    static func provisionalAfterIO(planProvisional: Bool, ioStarted: Bool) -> String? {
        planProvisional && ioStarted ? "the process started output IO but Core Audio did not report its output device at rebuild: retry for a native tap" : nil
    }

    /// Why a rebuilt tap cannot feed `ring` (another rate or width), or nil. Checked BEFORE the old tap is torn
    /// down, and the ring is then stalled with this reason: a default output at another rate must not leave a
    /// dead stream that looks alive.
    static func rebuildMismatch(rate: Double, channels: Int, device: String, ring: Ring) -> String? {
        guard rate != ring.rate || channels != ring.channels else { return nil }
        return "tap format changed: \(device) gives \(rate) Hz x\(channels), the ring is \(ring.rate) Hz x\(ring.channels) (the default output or the process's device changed); reopen the stream"
    }

    public func stop() {
        timer?.cancel()
        defaultListener?.remove()
        lock.withLock {
            stopped = true
            teardown()
        }
    }

    public var captureMeta: [String: Any] {
        lock.withLock {
            var d: [String: Any] = ["time_reference": "presentation", "latency_ms": latencyS * 1000, "channels": ring.channels,
                                    "downmixed_from": plan.downmixedFrom.map { $0 as Any } ?? NSNull(),
                                    "channels_dropped": plan.channelsDropped, "tap_mode": plan.mode, "tap_device": plan.deviceName]
            if plan.mode == "native" {
                // Channel labels per tapped output stream: ring channels [first_channel, first_channel + channels).
                d["tap_streams"] = zip(zip(plan.tapStreams, plan.tapWidths), TapStream.tapChannelOffsets(plan.tapWidths)).map {
                    ["stream": $0.0, "channels": $0.1, "first_channel": $1] as [String: Any] }
            }
            if plan.mode == "stereo_mixdown" {
                d["downmix_basis"] = plan.downmixBasis ?? NSNull()
                d["tap_awaiting_io"] = plan.provisional
                if let u = plan.upmixedFrom {
                    d["upmixed_from"] = u
                    d["warning_levels"] = "a \(u)-channel output folded up to a stereo mixdown: Core Audio does not report the upmix gain; do not trust absolute levels"
                }
                // Core Audio does not report its mixdown gain. One measurement exists: a 16 ch output folded to
                // stereo read 18.0 dB low (extension/README.md, BlackHole 16ch). So no gain is claimed here.
                d["downmix_gain_db"] = NSNull()
                if let n = plan.downmixedFrom {
                    d["warning_levels"] = "stereo mixdown of a \(n)-channel output: absolute levels can read low (16 ch read 18 dB low once); do not trust LUFS or peaks"
                }
            }
            return d
        }
    }

    public var sourceJSON: [String: Any] {
        let meta = captureMeta
        return lock.withLock { () -> [String: Any] in
            let d: [String: Any] = ["kind": kind, (system ? "excluded_processes" : "processes"): _processes.map { $0.json },
                                    "muted_source": mute, "mute_behavior": plan.muteBehavior,
                                    "clock_device": plan.deviceName, "drift_compensation": driftCompensation,
                                    "rebuilds": _rebuilds, "io_running": deviceRunning(aggID)]
            return d.merging(meta) { a, _ in a }
        }
    }

    deinit { stop() }
}

// MARK: - Device input

public final class DeviceStream: CaptureStream {
    public let ring: Ring
    public let kind = "device"
    public let device: AudioDeviceInfo
    public let channelsDropped: Int
    private var procID: AudioDeviceIOProcID?
    private var running = false
    private let startedUnix = nowUnix()
    private let latencyS: Double
    private let lock = NSLock()
    private var listeners: [PropertyListener] = []
    private let events = DispatchQueue(label: "earshot.device.events")
    static let maxChannels = 32

    public init(device: AudioDeviceInfo, ringSeconds: Double) throws {
        guard device.inputChannels > 0 else { throw CaptureError("device '\(device.name)' has no input channels") }
        guard device.sampleRate > 0 else { throw CaptureError("device '\(device.name)' reports no sample rate") }
        self.device = device
        let channels = min(device.inputChannels, DeviceStream.maxChannels)
        channelsDropped = device.inputChannels - channels
        ring = Ring(channels: channels, rate: device.sampleRate, seconds: ringSeconds)
        let latency = Double(deviceLatencyFrames(device.id, input: true)) / device.sampleRate
        latencyS = latency
        let ring = self.ring
        var proc: AudioDeviceIOProcID?
        let queue = DispatchQueue(label: "earshot.device", qos: .userInteractive)
        let st = AudioDeviceCreateIOProcIDWithBlock(&proc, device.id, queue) { _, inData, inTime, outData, _ in
            // Never play anything: clear any output buffers the HAL hands us.
            for b in UnsafeMutableAudioBufferListPointer(outData) { if let p = b.mData { memset(p, 0, Int(b.mDataByteSize)) } }
            let abl = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: inData))
            var offset = 0, frames = 0
            for b in abl {
                let n = Int(b.mNumberChannels)
                guard n > 0 else { continue }
                if let p = b.mData, offset < channels {
                    let f = Int(b.mDataByteSize) / (4 * n)
                    if frames == 0 { frames = f }
                    ring.writeInterleaved(p.assumingMemoryBound(to: Float.self), srcChannels: n, channelOffset: offset,
                                          frames: min(f, frames))
                }
                offset += n
            }
            guard frames > 0 else { return }
            ring.zero(channelsFrom: min(offset, channels), frames: frames)
            let t = inTime.pointee
            let unix = (t.mFlags.contains(.hostTimeValid) ? unixTime(ofHostTime: t.mHostTime) : nowUnix()) - latency
            ring.commit(frames: frames, sampleTime: t.mFlags.contains(.sampleTimeValid) ? t.mSampleTime : nil, unix: unix,
                        hostSeconds: t.mFlags.contains(.hostTimeValid) ? hostSeconds(t.mHostTime) : nil)
        }
        guard st == noErr, let proc else { throw CaptureError("AudioDeviceCreateIOProcIDWithBlock failed (OSStatus \(st))") }
        let ss = AudioDeviceStart(device.id, proc)
        if ss != noErr {
            AudioDeviceDestroyIOProcID(device.id, proc)
            throw CaptureError("AudioDeviceStart on '\(device.name)' failed (OSStatus \(ss)); a microphone needs Microphone permission")
        }
        procID = proc
        running = true
        // A rate or channel change would mislabel every later frame: stop publishing, with the reason. Reopen.
        listeners = [
            PropertyListener(device.id, kAudioDevicePropertyNominalSampleRate, queue: events) { [weak self] in self?.formatChanged() },
            PropertyListener(device.id, kAudioDevicePropertyStreamConfiguration, scope: kAudioObjectPropertyScopeInput,
                             queue: events) { [weak self] in self?.formatChanged() },
        ].compactMap { $0 }
    }

    private func formatChanged() {
        let rate = nominalRate(device.id)
        let ch = streamChannels(device.id, kAudioObjectPropertyScopeInput).reduce(0, +)
        guard rate != ring.rate || ch != device.inputChannels else { return }
        ring.stall(reason: "format changed: \(device.name) \(ring.rate) Hz x\(device.inputChannels) -> \(rate) Hz x\(ch); reopen the stream",
                   atUnix: nowUnix() - latencyS)
    }

    public var stalled: Bool {
        lock.withLock {
            running && (ring.stats.stallReason != nil || !deviceAlive(device.id)
                        || isStalled(ring, startedUnix: startedUnix, running: running))
        }
    }

    public func stop() {
        listeners.forEach { $0.remove() }
        lock.withLock {
            if let p = procID { AudioDeviceStop(device.id, p); AudioDeviceDestroyIOProcID(device.id, p) }
            procID = nil; running = false
        }
    }

    public var captureMeta: [String: Any] {
        ["time_reference": "presentation", "latency_ms": latencyS * 1000, "channels": ring.channels,
         "downmixed_from": NSNull(), "channels_dropped": channelsDropped]
    }

    public var sourceJSON: [String: Any] {
        var d: [String: Any] = ["kind": kind, "device": device.json,
                                "note": "a real microphone needs Microphone permission (TCC); BlackHole/Loopback are input devices too"]
        if channelsDropped > 0 { d["warning_channels"] = "only the first \(DeviceStream.maxChannels) of \(device.inputChannels) input channels are captured" }
        return d.merging(captureMeta) { a, _ in a }
    }

    deinit { stop() }
}
