// earshot-capture: Core Audio process taps, device inputs and browser tabs (via the extension).
//
//   earshot-capture list                     audio processes (JSON)
//   earshot-capture devices                  audio devices (JSON)
//   earshot-capture record --app <bundle id | name | system> [--pid N] --seconds S --out clip.wav [--mute]
//   earshot-capture serve [--lease-ttl-s N] [--idle-exit-s N]    the earshotd daemon ($EARSHOT_SOCK)
//   earshot-capture play --device <uid|name> --file f.wav [--allow-default] [--delay-s S]
//                                            play a WAV into an output device (refuses the default output)
//   earshot-capture permissions              System Audio Recording preflight (tap created and destroyed, no IO)
//   earshot-capture selftest                 Ring / parser checks, exit 1 on any failure
//
// Prints one JSON object on stdout. No driver, no sudo: macOS 14.2+ process taps.

import EarshotCapture
import Foundation

let helperStartedUnix = nowUnix()
let args = CommandLine.arguments

func arg(_ name: String) -> String? {
    guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
    return args[i + 1]
}

func record(app: String, pid: pid_t?, seconds: Double, out: URL, mute: Bool) throws -> [String: Any] {
    let system = app == "system" && pid == nil
    var matched: [AudioProcess] = []
    if !system {
        matched = try findProcesses(app, pid: pid)
        if matched.isEmpty {
            throw CaptureError("no audio process matches '\(app)'. Is it running? Try `earshot-capture list`.")
        }
    }
    try requireAudioCapturePermission()
    let stream = try TapStream(processes: matched, system: system, mute: mute, ringSeconds: seconds + 1, byBundle: pid == nil)
    // `seconds` of wall (presentation) time from the first frame; audio verbatim, holes as metadata.
    // `stream.ring` is read each time: a tap opened before its process played is rebuilt natively into a new ring.
    let deadline = nowUnix() + seconds + 2
    var first: Double?
    while nowUnix() < deadline {
        let ring = stream.ring
        if first == nil, ring.available().total > 0 { first = ring.unix(ofFrame: ring.available().oldest) }
        if let f = first, ring.stats.lastWriteUnix >= f + seconds { break }
        Thread.sleep(forTimeInterval: 0.01)
    }
    let meta = stream.captureMeta
    stream.stop()
    let ring = stream.ring
    let snap = first.map { ring.export(fromUnix: $0, toUnix: $0 + seconds) } ?? ring.read(from: 0, to: 0)
    let target = Int64(seconds * ring.rate)
    let stats = ring.stats
    var result = try writeWav(snap, rate: ring.rate, to: out)
    result["ok"] = true
    result["capture_timeline_gaps"] = stats.gaps
    result["capture_gap_frames"] = stats.gapFrames
    result["capture_quiet_frames"] = stats.quietFrames
    result["capture_holes"] = snap.holes.map { $0.json }
    result.merge(meta) { _, b in b }
    result["muted_source"] = mute
    result["helper_started_unix"] = helperStartedUnix
    result["first_frame_unix"] = first ?? NSNull()
    result["source"] = system ? "system" : "app"
    result["processes"] = matched.map { $0.json }
    let frames = snap.frames
    if frames > 0, (result["digital_silence_ratio"] as? Double) == 1 {
        result["warning"] = "all samples are zero: the source was silent, or System Audio Recording permission is not granted (System Settings > Privacy & Security > Screen & System Audio Recording)."
    }
    if Int64(frames) < target - 1 { result["warning_short"] = "captured \(frames) of \(target) frames" }
    return result
}

do {
    switch args.count > 1 ? args[1] : "" {
    case "list":
        print(jsonString(["ok": true, "processes": try listProcesses().map { $0.json }]))
    case "permissions":
        print(jsonString(audioCapturePermission().merging(["ok": true]) { a, _ in a }))
    case "devices":
        print(jsonString(["ok": true, "devices": try listDevices().map { $0.json }]))
    case "record":
        guard let secondsText = arg("--seconds"), let seconds = Double(secondsText), seconds > 0, seconds <= 600,
              let outPath = arg("--out") else {
            throw CaptureError("usage: record --app <id|name|system> [--pid N] --seconds S (0-600] --out file.wav [--mute]")
        }
        let pid = arg("--pid").flatMap { pid_t($0) }
        let app = arg("--app") ?? (pid != nil ? "" : "system")
        if args.contains("--mute") && app == "system" && pid == nil && !args.contains("--allow-system-mute") {
            throw CaptureError("--mute on system silences the whole Mac; add --allow-system-mute if that is intended")
        }
        print(jsonString(try record(app: app, pid: pid, seconds: seconds,
                                    out: URL(fileURLWithPath: outPath), mute: args.contains("--mute"))))
    case "serve":
        setvbuf(stdout, nil, _IOLBF, 0)
        let d = Daemon(leaseTTL: arg("--lease-ttl-s").flatMap(Double.init), idleExit: arg("--idle-exit-s").flatMap(Double.init))
        try d.run()
    case "play":
        guard let dev = arg("--device"), let file = arg("--file") else {
            throw CaptureError("usage: play --device <uid|name> --file f.wav [--allow-default] [--delay-s S]")
        }
        let delay = arg("--delay-s").flatMap(Double.init) ?? 0
        guard (0...600).contains(delay) else { throw CaptureError("--delay-s must be in [0, 600]") }
        var r = try playFile(URL(fileURLWithPath: file), device: dev, allowDefault: args.contains("--allow-default"), delay: delay)
        r["ok"] = true
        print(jsonString(r))
    case "selftest":
        exit(runSelfTest() == 0 ? 0 : 1)
    default:
        throw CaptureError("usage: earshot-capture list | devices | permissions | record --app <id|name|system> --seconds S --out file.wav [--mute] | play --device D --file f.wav | serve | selftest")
    }
} catch let e as CaptureError {
    print(jsonString(["ok": false, "error": e.message])); exit(1)
} catch {
    print(jsonString(["ok": false, "error": "\(error)"])); exit(1)
}
