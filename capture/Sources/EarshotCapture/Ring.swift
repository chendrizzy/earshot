// Rolling audio buffer: one writer (an IO thread or the tab bridge), many readers.
//
// Audio is stored verbatim, in arrival order, and never moved or rewritten. Discontinuities are metadata:
// the timeline is a list of segments (first frame, a wall-time anchor, and the kind of break that began it)
// plus wall-time marks (a 'loss' the extension reported, a 'format' change). A window read (`export`) maps
// wall time to frames per segment, copies audio exactly, inserts silence only into the exported copy where a
// break skipped time, and returns every break as a labelled hole at its clip-relative time.
// The writer copies into planar storage without a lock, then publishes the new frame count under a tiny
// lock. Readers copy at most `seconds` of audio, and storage holds 2 s more than that, so a reader's region
// cannot be overwritten unless one copy takes longer than 2 s. Nothing published is ever rewritten, so
// readers need no retry.
// A quiet source (a tap whose IOProc does not fire while the tapped process plays nothing) is zero-filled by
// wall clock (`fillQuiet`): that is real silence (the process rendered nothing), counted as quiet frames.
import Foundation
import os

public struct RingStats {
    public let total: Int64          // frames ever written
    public let anchorFrame: Int64    // newest anchor: frame index whose wall time is anchorUnix
    public let anchorUnix: Double
    public let gaps: Int             // forward timeline breaks, exported as silence
    public let gapFrames: Double     // frames of wall time the source never delivered (forward breaks)
    public let overlapFrames: Double // frames of wall time delivered twice (backward breaks)
    public let splices: Int          // small forward wall jumps joined edge to edge (not filled)
    public let reanchors: Int        // timeline restarts (rebuild, backward jump, quiet overshoot)
    public let lastWriteUnix: Double
    public let lastCommitUnix: Double // wall clock when the writer last committed (stall detection)
    public let quietFrames: Double   // zero frames for a quiet source (real silence, not holes)
    public let stallReason: String?  // the stream's format changed: nothing is published after it
    public var marks = 0             // loss / format / reanchor marks ever recorded (merged extensions not counted)
}

/// A discontinuity in an exported clip. `atS` is clip-relative; `durMs` >= 0 is the clip span it affects
/// (inserted silence for a gap, repeated wall time for an overlap, skipped wall time for a splice).
public struct CaptureHole: Equatable {
    public let atS: Double
    public let durMs: Double
    public let kind: String          // gap | splice | loss | reanchor | format
    public let wallJumpMs: Double?   // signed wall-time jump at a segment break (nil for marks)
    public let cause: String?
    /// Shared protocol: 'stream' (the stored stream itself has a discontinuity) or 'source' (one sub-source of a
    /// tab was left out or late while the mix stayed continuous; `source` names it).
    public var scope: String = "stream"
    public var source: String?
    public var json: [String: Any] {
        var d: [String: Any] = ["at_s": atS, "dur_ms": durMs, "kind": kind, "scope": scope]
        if let wallJumpMs { d["wall_jump_ms"] = wallJumpMs }
        if let cause { d["cause"] = cause }
        if let source { d["source"] = source }
        return d
    }
}

public struct Snapshot {
    public let planar: [[Float]]
    public let startFrame: Int64
    public let startUnix: Double?
    public let holes: [CaptureHole]
    public var gapsInWindow: Int { holes.count }
    public var frames: Int { planar.first?.count ?? 0 }
}

public final class Ring: @unchecked Sendable {
    public let channels: Int
    public let rate: Double
    public let seconds: Double
    public let capacity: Int
    private let data: [UnsafeMutablePointer<Float>]

    struct Segment {
        let frame: Int64          // first frame of the segment
        var anchorFrame: Int64    // newest commit in it: its wall time is anchorUnix
        var anchorUnix: Double
        let kind: String?         // break that began it: gap / splice / reanchor; nil = start or quiet resume
        let fill: Bool            // a forward wall jump into it is exported as silence (false: splice)
        var cause: String? = nil  // why the break happened, when known (a rebuild, a wall-clock step)
    }
    struct Mark {
        let unix: Double; var durMs: Double; let kind: String; let cause: String?
        var scope = "stream"; var source: String? = nil
    }

    private struct Published {
        var total: Int64 = 0
        var segments: [Segment] = []
        var marks: [Mark] = []
        var gaps = 0, splices = 0, reanchors = 0
        var marksAdded = 0         // marks ever recorded (merged extensions not counted): the event log diffs it
        var gapFrames = 0.0, overlapFrames = 0.0, quietFrames = 0.0
        var lastWriteUnix = 0.0
        var lastCommitUnix = 0.0
        var reanchorNext = false   // set by another thread (rebuild): the next commit restarts the timeline
        var reanchorCause: String?
        var stallReason: String?
    }
    private let state = OSAllocatedUnfairLock(initialState: Published())

    // Writer-only state (touched only by the single writer thread).
    private var wTotal: Int64 = 0
    private var nextSampleTime = -1.0
    private var nextUnix = -1.0
    private var afterQuiet = false  // the next real commit follows a quiet fill
    // Rate cross-check window: host seconds of its first commit, frames committed since, and its wall time.
    private var winHost = -1.0
    private var winFrames = 0
    private var winUnix = -1.0, prevWinUnix = -1.0
    // unix - host of the current segment (host-timed commits): placement follows the monotonic host clock and is
    // mapped to wall time through this, so a wall-clock step cannot move audio already stored.
    private var wOffset: Double?
    private var pendingStep: Double?  // a deviation seen on one commit: a step only if the next one agrees
    /// Frames per host second over a window of at least `rateWindow` s that differ from `rate` by more than this
    /// are a rate change. Clock physics, not a detector threshold: real device clocks differ by < 0.01 %, the
    /// smallest common rate change (48 -> 44.1 kHz) is 8.1 %, and over 0.5 s 2 % tolerates 10 ms of HAL / Bluetooth
    /// timestamp error (one callback of 32 frames is 0.67 ms, so a single-interval check stalled on ~7 us of jitter).
    static let rateMismatch = 0.02, rateWindow = 0.5
    /// A change of the wall-minus-host offset larger than this between commits is a wall-clock step (NTP step, a
    /// manual time change): slewing moves it by < 0.5 ms/s. Same 2 ms as the tab path's OFFSET_STEP_MS.
    static let wallStep = 0.002
    static let maxSegments = 4096, maxMarks = 1024

    public init(channels: Int, rate: Double, seconds: Double) {
        precondition(rate > 0 && seconds > 0, "Ring needs a positive rate and length")
        self.channels = max(1, channels)
        self.rate = rate
        self.seconds = seconds
        let cap = Int((seconds + 2) * rate)
        capacity = cap
        data = (0..<max(1, channels)).map { _ in
            let p = UnsafeMutablePointer<Float>.allocate(capacity: cap)
            p.initialize(repeating: 0, count: cap)
            return p
        }
    }

    deinit { data.forEach { $0.deallocate() } }

    /// The next commit restarts the timeline as a 'reanchor' break judged by wall time (after a stream rebuild:
    /// the new aggregate's sample clock starts over). Any thread.
    func resetSampleClock(cause: String? = nil) { state.withLock { $0.reanchorNext = true; $0.reanchorCause = cause } }

    /// Stop publishing frames: the stream's format changed under it. Records a 'format' mark. Any thread.
    func stall(reason: String, atUnix: Double) {
        state.withLock { s in
            guard s.stallReason == nil else { return }
            s.stallReason = reason
            // At the end of the published audio: nothing after it is kept, and a listener fires after the change.
            let at = s.total > 0 ? min(atUnix, s.lastWriteUnix) : atUnix
            s.marksAdded += 1; s.marks.append(Mark(unix: at, durMs: 0, kind: "format", cause: reason))
        }
    }

    /// Resume after a stall (a rebuild found a usable format again); the next commit is a reanchor.
    func clearStall(cause: String? = nil) { state.withLock { $0.stallReason = nil; $0.reanchorNext = true; $0.reanchorCause = cause } }

    /// A loss the source reported, in wall times. Any thread.
    func addMark(fromUnix: Double, toUnix: Double, kind: String, cause: String?, scope: String = "stream", source: String? = nil) {
        state.withLock { s in
            // A source left out for a while arrives as one mark per 40 ms tick: extend the last mark of the same
            // kind, cause, scope and source when this one starts within 1 ms of its end (one hole, not hundreds).
            if let i = s.marks.indices.last, s.marks[i].kind == kind, s.marks[i].cause == cause,
               s.marks[i].scope == scope, s.marks[i].source == source {
                let end = s.marks[i].unix + s.marks[i].durMs / 1000
                if fromUnix <= end + 0.001 && toUnix >= s.marks[i].unix {
                    s.marks[i].durMs = max(end, toUnix) * 1000 - s.marks[i].unix * 1000
                    return
                }
            }
            if s.marks.count >= Ring.maxMarks { s.marks.removeFirst() }
            s.marksAdded += 1; s.marks.append(Mark(unix: fromUnix, durMs: max(0, toUnix - fromUnix) * 1000, kind: kind, cause: cause,
                                scope: scope, source: source))
        }
    }

    // MARK: writer

    /// Copy `frames` frames from interleaved `src` (srcChannels wide) into ring channels starting at `channelOffset`.
    /// Call once per buffer, then `commit` once per callback.
    func writeInterleaved(_ src: UnsafePointer<Float>, srcChannels: Int, channelOffset: Int, frames: Int) {
        guard frames > 0, srcChannels > 0, frames <= capacity else { return }
        let pos = Int(wTotal % Int64(capacity))
        let first = min(frames, capacity - pos)
        for c in 0..<srcChannels where channelOffset + c < channels {
            let dst = data[channelOffset + c]
            if srcChannels == 1 {
                (dst + pos).update(from: src, count: first)
                if frames > first { dst.update(from: src + first, count: frames - first) }
            } else {
                for f in 0..<first { dst[pos + f] = src[f * srcChannels + c] }
                for f in first..<frames { dst[f - first] = src[f * srcChannels + c] }
            }
        }
    }

    /// Planar input (one pointer per channel).
    func writePlanar(_ chans: [UnsafePointer<Float>], frames: Int) {
        for (c, p) in chans.enumerated() { writeInterleaved(p, srcChannels: 1, channelOffset: c, frames: frames) }
    }

    /// Zero channels a callback did not supply, so stale audio never leaks into a snapshot.
    func zero(channelsFrom: Int, frames: Int) {
        guard channelsFrom < channels, frames > 0, frames <= capacity else { return }
        let pos = Int(wTotal % Int64(capacity))
        let first = min(frames, capacity - pos)
        for c in channelsFrom..<channels {
            (data[c] + pos).update(repeating: 0, count: first)
            if frames > first { data[c].update(repeating: 0, count: frames - first) }
        }
    }

    /// Publish `frames` new frames (already written at the write position).
    /// `sampleTime`: device sample time of the first frame (nil if unknown: continuity is judged by `unix`).
    /// `unix`: wall (presentation) time of the first frame.
    /// `hostSeconds`: the HAL's host time of the first frame (mach seconds) for the rate cross-check.
    func commit(frames: Int, sampleTime: Double?, unix: Double, hostSeconds: Double? = nil) {
        commit(frames: frames, sampleTime: sampleTime, unix: unix, quiet: false, host: hostSeconds)
    }

    /// Zero-fill a quiet source's timeline up to wall time `toUnix` (from `fromUnix` when nothing was written
    /// yet, or after a rebuild: the rebuild's own downtime is a reanchor hole, not quiet). Writer thread only.
    func fillQuiet(toUnix: Double, fromUnix: Double) {
        let restart = state.withLock { $0.reanchorNext }
        let start = nextUnix >= 0 && !restart ? nextUnix : fromUnix
        var left = Int(((toUnix - start) * rate + 1e-6).rounded(.down))  // 1e-6: float noise in the wall times
        guard left > 0 else { return }
        var unix = start
        let piece = max(1, Int(rate * 0.5))  // well under the 2 s of slack behind the readable window
        while left > 0 {
            let n = min(piece, left)
            zero(channelsFrom: 0, frames: n)
            commit(frames: n, sampleTime: nil, unix: unix, quiet: true, host: nil)
            unix += Double(n) / rate
            left -= n
        }
        nextSampleTime = -1
        afterQuiet = true
    }

    private func commit(frames: Int, sampleTime: Double?, unix: Double, quiet: Bool, host: Double?) {
        guard frames > 0, frames <= capacity else { return }
        let (restart, restartCause) = state.withLock { ($0.reanchorNext, $0.reanchorCause) }
        let oneFrame = 1 / rate
        let jump = nextUnix >= 0 ? unix - nextUnix : 0  // signed wall jump from where the last commit ended
        // The break (if any) this commit starts. Kinds follow the shared protocol.
        var brk: (kind: String?, fill: Bool)?
        if nextUnix < 0 {
            brk = nil  // the first commit opens the first segment
        } else if restart {
            brk = ("reanchor", true)  // a new aggregate / clock: always recorded, whatever the jump
        } else if afterQuiet && !quiet {
            // Resuming after a quiet fill: a forward rest is more real silence (unlabelled); a fill that ran past
            // the first real frame repeats wall time and is labelled.
            if jump <= -oneFrame { brk = ("reanchor", true) } else if jump >= oneFrame { brk = (nil, true) }
        } else if let t = sampleTime, nextSampleTime >= 0 {
            // The device's sample clock is the truth for continuity: any jump of a frame or more is a break.
            let d = t - nextSampleTime
            if d >= 1 { brk = ("gap", true) } else if d <= -1 { brk = ("reanchor", true) }
        } else if jump >= oneFrame {
            // Judged by wall stamps. A stamp is taken once per chunk, so its error is under one chunk: a forward
            // jump shorter than this chunk cannot be told from stamp error and is joined edge to edge ('splice',
            // recorded, not filled); one chunk or more (a dropped chunk is exactly one) is missing time ('gap').
            brk = jump >= Double(frames) / rate - oneFrame / 2 ? ("gap", true) : ("splice", false)
        } else if jump <= -oneFrame {
            brk = ("reanchor", true)
        }
        var cause = restart ? restartCause : nil
        // Host-timed commits: the wall offset (unix - host) only slews; a jump between commits is a wall step.
        // A step must hold for two commits: one wall read delayed by preemption is not a step.
        let offNow = host.map { unix - $0 }
        var deviant = false
        if brk == nil, let o = offNow, let w = wOffset, abs(o - w) > Ring.wallStep {
            if let p = pendingStep, abs((o - w) - p) < Ring.wallStep / 2 {
                brk = ("reanchor", true)
                cause = String(format: "wall clock stepped %+.1f ms (the host clock did not): later audio is mapped to the new wall time", (o - w) * 1000)
                pendingStep = nil
            } else { pendingStep = o - w; deviant = true }
        } else { pendingStep = nil }
        // The device's own clock says how fast the stream runs, judged over >= rateWindow s of callbacks: a rate
        // change shows within a window even if the HAL's property notification is late or never comes (the
        // listener is the first path; on BlackHole 16ch it fired before any frame at the new rate, measured
        // 2026-11-29). One callback interval is too short: HAL timestamp jitter alone would read as a rate change.
        var rateStall: String?
        var stallFromUnix = unix
        if brk != nil || sampleTime == nil || host == nil {
            winHost = -1
        } else if let h = host, winHost >= 0, h - winHost >= Ring.rateWindow {
            let measured = Double(winFrames) / (h - winHost)
            if abs(measured / rate - 1) > Ring.rateMismatch {
                rateStall = "format changed: the device delivers \(Int(measured.rounded())) frames/s on its own clock (over \(String(format: "%.2f", h - winHost)) s), ring is \(rate) Hz; reopen the stream"
                stallFromUnix = prevWinUnix >= 0 ? prevWinUnix : winUnix  // the change can lie anywhere in the last two windows
            }
            prevWinUnix = winUnix
            winHost = -1
        }
        if winHost < 0, sampleTime != nil, let h = host { winHost = h; winFrames = 0; winUnix = unix }
        winFrames += frames
        let start = wTotal
        let total = start + Int64(frames)
        let wall = nowUnix()
        let brkFinal = brk, causeFinal = cause, stallWhy = rateStall, stallFrom = stallFromUnix
        // Wall placement of this commit: through the segment's host mapping when it has one (a new segment, or a
        // segment that had none yet, takes this commit's offset).
        let newOffset: Double? = brk != nil || wOffset == nil ? offNow
            : deviant ? wOffset : wOffset.map { w in w + (offNow.map { $0 - w } ?? 0) * 0.01 }
        let placed = host.flatMap { h in newOffset.map { h + $0 } } ?? unix
        let published: Bool = state.withLock { s in
            if let why = stallWhy, s.stallReason == nil {
                s.stallReason = why
                // Audio published since the window(s) that measured the change may be at the new rate: the hole
                // covers it.
                let from = min(stallFrom, s.lastWriteUnix)
                s.marksAdded += 1; s.marks.append(Mark(unix: from, durMs: max(0, s.lastWriteUnix - from) * 1000, kind: "format", cause: why))
            }
            if s.stallReason != nil { return false }
            if restart { s.reanchorNext = false; s.reanchorCause = nil }
            s.total = total
            if quiet { s.quietFrames += Double(frames) }
            if let b = brkFinal {
                if b.kind == "gap" { s.gaps += 1; s.gapFrames += max(0, jump * rate) }
                if b.kind == "splice" { s.splices += 1 }
                if b.kind == "reanchor" { s.reanchors += 1 }
                if jump < 0 { s.overlapFrames += -jump * rate }
                if b.kind == nil && jump > 0 { s.quietFrames += jump * rate }
                if s.segments.count >= Ring.maxSegments { s.segments.removeFirst() }
                s.segments.append(Segment(frame: start, anchorFrame: start, anchorUnix: placed, kind: b.kind, fill: b.fill,
                                          cause: causeFinal))
            } else if s.segments.isEmpty {
                s.segments.append(Segment(frame: start, anchorFrame: start, anchorUnix: placed, kind: nil, fill: true))
            } else {
                s.segments[s.segments.count - 1].anchorFrame = start
                s.segments[s.segments.count - 1].anchorUnix = placed
            }
            // Drop timeline entries wholly older than the readable window.
            let oldest = total - Int64(seconds * rate)
            while s.segments.count > 1 && s.segments[1].frame <= oldest { s.segments.removeFirst() }
            if let f = s.segments.first {
                let oldestUnix = f.anchorUnix + Double(max(oldest, f.frame) - f.anchorFrame) / rate
                s.marks.removeAll { $0.unix + $0.durMs / 1000 < oldestUnix - 1 }
            }
            s.lastWriteUnix = placed + Double(frames) / rate
            s.lastCommitUnix = wall
            return true
        }
        guard published else { return }
        if !quiet { afterQuiet = false }
        wTotal = total
        nextSampleTime = sampleTime.map { $0 + Double(frames) } ?? -1
        nextUnix = unix + Double(frames) / rate
        if host != nil { wOffset = newOffset } else if brkFinal != nil { wOffset = nil }
    }

    // MARK: readers

    public var stats: RingStats {
        state.withLock { s in
            let a = s.segments.last
            return RingStats(total: s.total, anchorFrame: a?.anchorFrame ?? -1, anchorUnix: a?.anchorUnix ?? 0,
                             gaps: s.gaps, gapFrames: s.gapFrames, overlapFrames: s.overlapFrames, splices: s.splices,
                             reanchors: s.reanchors, lastWriteUnix: s.lastWriteUnix, lastCommitUnix: s.lastCommitUnix,
                             quietFrames: s.quietFrames, stallReason: s.stallReason, marks: s.marksAdded)
        }
    }

    /// Frames currently readable: [oldest, total).
    public func available() -> (oldest: Int64, total: Int64) {
        let total = state.withLock { $0.total }
        return (max(0, total - Int64(seconds * rate)), total)
    }

    /// Wall (presentation) time of frame `f`, from the anchor of the segment holding it.
    public func unix(ofFrame f: Int64) -> Double? {
        let segs = state.withLock { $0.segments }
        guard let s = segs.last(where: { $0.frame <= f }) ?? segs.first else { return nil }
        return s.anchorUnix + Double(f - s.anchorFrame) / rate
    }

    /// Verbatim copy of stored frames [from, to), clipped to what is readable (no holes inserted).
    public func read(from: Int64, to: Int64) -> Snapshot {
        let (oldest, total) = available()
        let a = max(from, oldest), b = min(to, total)
        let n = Int(max(0, b - a))
        var planar = [[Float]](repeating: [Float](repeating: 0, count: n), count: channels)
        if n > 0 { for c in 0..<channels { copy(c, from: a, count: n, into: &planar[c], at: 0) } }
        return Snapshot(planar: planar, startFrame: a, startUnix: n > 0 ? unix(ofFrame: a) : nil, holes: [])
    }

    private func copy(_ c: Int, from a: Int64, count n: Int, into out: inout [Float], at o: Int) {
        let pos = Int(a % Int64(capacity))
        let first = min(n, capacity - pos)
        out.withUnsafeMutableBufferPointer { p in
            (p.baseAddress! + o).update(from: data[c] + pos, count: first)
            if n > first { (p.baseAddress! + o + first).update(from: data[c], count: n - first) }
        }
    }

    /// The wall-time window [a, b): stored audio copied verbatim per segment; where a segment break skipped
    /// forward in time, silence is inserted into this copy only. Every break and mark comes back as a hole.
    public func export(fromUnix a: Double, toUnix b: Double) -> Snapshot {
        let (segs, marks, total) = state.withLock { ($0.segments, $0.marks, $0.total) }
        let oldest = max(0, total - Int64(seconds * rate))
        struct Piece { let clip: Int; let frame: Int64; let n: Int; let unix: Double }
        var pieces: [Piece] = []
        var holes: [CaptureHole] = []
        var clip = 0
        var cur: Double?
        let oneFrame = 1 / rate
        for (i, s) in segs.enumerated() {
            let f0 = max(s.frame, oldest), f1 = i + 1 < segs.count ? segs[i + 1].frame : total
            guard f1 > f0 else { continue }
            // The frame boundary nearest wall time t (a window [a, b) cut on frame boundaries keeps its exact length).
            func frameAt(_ t: Double) -> Int64 {
                min(f1, max(f0, s.anchorFrame + Int64(((t - s.anchorUnix) * rate).rounded())))
            }
            let fa = frameAt(a), fb = frameAt(b)
            guard fb > fa else { continue }
            let ua = s.anchorUnix + Double(fa - s.anchorFrame) / rate
            if let c = cur {
                let jump = ua - c
                let at = Double(clip) / rate
                if jump >= oneFrame && s.fill {
                    let n = Int((jump * rate).rounded())
                    if let k = s.kind { holes.append(CaptureHole(atS: at, durMs: Double(n) / rate * 1000, kind: k, wallJumpMs: jump * 1000, cause: s.cause)) }
                    clip += n  // silence: the output starts zeroed
                } else if jump >= oneFrame {
                    holes.append(CaptureHole(atS: at, durMs: jump * 1000, kind: s.kind ?? "splice", wallJumpMs: jump * 1000, cause: s.cause))
                } else if jump <= -oneFrame {
                    holes.append(CaptureHole(atS: at, durMs: -jump * 1000, kind: s.kind ?? "reanchor", wallJumpMs: jump * 1000, cause: s.cause))
                } else if let k = s.kind, fa == s.frame {
                    holes.append(CaptureHole(atS: at, durMs: 0, kind: k, wallJumpMs: jump * 1000, cause: s.cause))
                }
            }
            pieces.append(Piece(clip: clip, frame: fa, n: Int(fb - fa), unix: ua))
            clip += Int(fb - fa)
            cur = s.anchorUnix + Double(fb - s.anchorFrame) / rate
        }
        guard let firstPiece = pieces.first else {
            return Snapshot(planar: [[Float]](repeating: [], count: channels), startFrame: oldest, startUnix: nil, holes: [])
        }
        var planar = [[Float]](repeating: [Float](repeating: 0, count: clip), count: channels)
        for p in pieces { for c in 0..<channels { copy(c, from: p.frame, count: p.n, into: &planar[c], at: p.clip) } }
        // Marks (wall time) to clip positions: inside the piece that covers them, else at that piece's end.
        let lastPiece = pieces[pieces.count - 1]
        let endUnix = lastPiece.unix + Double(lastPiece.n) / rate
        for m in marks where m.unix <= endUnix && m.unix + m.durMs / 1000 >= firstPiece.unix {
            let p = pieces.last { $0.unix <= m.unix } ?? firstPiece
            let into = max(0, min(Double(p.n), (m.unix - p.unix) * rate))
            let dur = m.unix < firstPiece.unix ? m.durMs - (firstPiece.unix - m.unix) * 1000 : m.durMs
            holes.append(CaptureHole(atS: (Double(p.clip) + into) / rate, durMs: dur, kind: m.kind, wallJumpMs: nil, cause: m.cause,
                                     scope: m.scope, source: m.source))
        }
        holes.sort { $0.atS < $1.atS }
        return Snapshot(planar: planar, startFrame: firstPiece.frame, startUnix: firstPiece.unix, holes: holes)
    }

    /// The newest `s` seconds of stored frames, verbatim (levels and tests; snapshots use `exportLast`).
    public func readLast(seconds s: Double) -> Snapshot {
        let total = available().total
        return read(from: total - Int64(s * rate), to: total)
    }

    /// The last `s` seconds of wall time, ending where the newest audio ends.
    public func exportLast(seconds s: Double) -> Snapshot {
        let end = stats.lastWriteUnix
        return export(fromUnix: end - s, toUnix: end)
    }

    /// True when every 10 ms block of the most recent `window` seconds is at/above (`above`) or below `thr` dB rms
    /// (max over channels); `frames` is how many frames were examined. A window mean would call a window "sound"
    /// as soon as one sample of tone entered it, so `wait` needs this to honour "for hold_s".
    public func sustained(window: Double, above: Bool, thr: Double) -> (met: Bool, frames: Int) {
        let (oldest, total) = available()
        let a = max(oldest, total - Int64(window * rate))
        let n = Int(total - a)
        guard n > 0 else { return (false, 0) }
        let block = max(1, Int(rate * 0.01))
        var s = a
        while s < total {
            let e = min(total, s + Int64(block))
            var best = 0.0
            for c in 0..<channels {
                var ss = 0.0
                for f in s..<e { let v = data[c][Int(f % Int64(capacity))]; ss += Double(v * v) }
                best = max(best, ss / Double(e - s))
            }
            let db = best > 0 ? 10 * log10(best) : -Double.infinity
            if above ? db < thr : db >= thr { return (false, n) }
            s = e
        }
        return (true, n)
    }

    /// Peak and RMS (dBFS, max over channels; nil = digital silence) of the most recent `window` seconds.
    public func levels(window: Double) -> (peakDB: Double?, rmsDB: Double?, frames: Int) {
        let (oldest, total) = available()
        let a = max(oldest, total - Int64(window * rate))
        let n = Int(total - a)
        guard n > 0 else { return (nil, nil, 0) }
        var peak: Float = 0
        var bestMS = 0.0
        for c in 0..<channels {
            var ss = 0.0
            for i in 0..<n {
                let v = data[c][Int((a + Int64(i)) % Int64(capacity))]
                peak = max(peak, abs(v))
                ss += Double(v * v)
            }
            bestMS = max(bestMS, ss / Double(n))
        }
        return (peak > 0 ? 20 * log10(Double(peak)) : nil, bestMS > 0 ? 10 * log10(bestMS) : nil, n)
    }
}
