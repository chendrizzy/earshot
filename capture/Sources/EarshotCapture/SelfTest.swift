// `earshot-capture selftest`: Ring, copy paths, levels, time mapping, capture holes and the tab frame parser,
// without audio hardware. Returns the failure count.
import CoreAudio
import Foundation

public func runSelfTest() -> Int {
    var failures = 0
    var checks = 0
    func expect(_ ok: Bool, _ what: String) {
        checks += 1
        if !ok { failures += 1; print("FAIL: \(what)") }
    }
    func val(_ c: Int, _ i: Int64) -> Float { Float(c * 1_000_000) + Float(i % 999_983) }

    // 1. Planar writes through several wraparounds, odd chunk sizes; read back exactly.
    do {
        let rate = 1000.0
        let ring = Ring(channels: 2, rate: rate, seconds: 3)  // capacity 5000
        var written: Int64 = 0
        var chunk = 37
        var straddled = 0, windowsExact = true
        while written < 23_456 {
            let n = chunk
            let a = (0..<n).map { val(0, written + Int64($0)) }
            let b = (0..<n).map { val(1, written + Int64($0)) }
            a.withUnsafeBufferPointer { pa in b.withUnsafeBufferPointer { pb in
                ring.writePlanar([pa.baseAddress!, pb.baseAddress!], frames: n)
            } }
            ring.commit(frames: n, sampleTime: Double(written), unix: 1000 + Double(written) / rate)
            written += Int64(n)
            chunk = chunk * 7 % 613 + 1
            // The newest 700 frames, read after every chunk: this crosses the physical wrap many times.
            if written >= 700 {
                let k = written - 700
                if Int(k % Int64(ring.capacity)) + 700 > ring.capacity { straddled += 1 }
                let w = ring.read(from: k, to: written)
                for c in 0..<2 { for i in 0..<700 where w.planar[c][i] != val(c, k + Int64(i)) { windowsExact = false; break } }
            }
        }
        let (oldest, total) = ring.available()
        expect(total == written, "ring total \(total) == written \(written)")
        expect(oldest == written - 3000, "oldest readable = total - seconds*rate")
        let s = ring.read(from: oldest, to: total)
        var exact = s.frames == 3000 && s.startFrame == oldest
        for c in 0..<2 { for i in 0..<s.frames where s.planar[c][i] != val(c, oldest + Int64(i)) { exact = false; break } }
        expect(exact, "planar ring read is bit-exact (channel order kept)")
        expect(straddled > 0 && windowsExact, "reads straddling the storage wrap are bit-exact (\(straddled) straddled)")
        let tooOld = ring.read(from: 0, to: 10)
        expect(tooOld.frames == 0, "frames older than the ring are not readable")
        let last = ring.readLast(seconds: 0.5)
        expect(last.frames == 500 && last.startFrame == total - 500 && last.planar[1][499] == val(1, total - 1), "readLast")
        // 4. Frame <-> unix mapping.
        let win = ring.export(fromUnix: 1000 + 21, toUnix: 1000 + 21.5)
        expect(win.startFrame == 21_000 && win.frames == 500 && win.holes.isEmpty && win.planar[1][0] == val(1, 21_000),
               "export of a wall window on a contiguous clock (\(win.startFrame), \(win.frames), \(win.holes))")
        expect(abs((ring.unix(ofFrame: 20_000) ?? 0) - 1020) < 1e-9, "unix(ofFrame:)")
        expect(s.startUnix.map { abs($0 - (1000 + Double(oldest) / rate)) < 1e-9 } ?? false, "snapshot start_unix")
        expect(ring.stats.gaps == 0, "no gaps on a contiguous sample clock")
    }

    // 2. Interleaved copy (stereo buffer) and multi-buffer channel offsets + zero fill of missing channels.
    do {
        let ring = Ring(channels: 4, rate: 100, seconds: 1)  // capacity 300
        for round in 0..<5 {  // crosses the wrap
            let n = 97
            var inter = [Float](repeating: 0, count: n * 2)
            for f in 0..<n { inter[2 * f] = Float(round * 1000 + f); inter[2 * f + 1] = -Float(round * 1000 + f) }
            let mono = (0..<n).map { Float($0) + 0.5 }
            inter.withUnsafeBufferPointer { ring.writeInterleaved($0.baseAddress!, srcChannels: 2, channelOffset: 0, frames: n) }
            mono.withUnsafeBufferPointer { ring.writeInterleaved($0.baseAddress!, srcChannels: 1, channelOffset: 2, frames: n) }
            ring.zero(channelsFrom: 3, frames: n)
            ring.commit(frames: n, sampleTime: Double(round * n), unix: 50 + Double(round * n) / 100)
        }
        let s = ring.readLast(seconds: 0.97)
        var ok = s.frames == 97
        for f in 0..<97 where s.planar[0][f] != Float(4000 + f) || s.planar[1][f] != -Float(4000 + f)
            || s.planar[2][f] != Float(f) + 0.5 || s.planar[3][f] != 0 { ok = false; break }
        expect(ok, "interleaved de-interleave, channel offset, zero of missing channels")
    }

    // 3. Levels: 0.5 amplitude sine -> peak -6.02 dB, rms -9.03 dB; silence -> nil (JSON null).
    do {
        let rate = 48_000.0
        let ring = Ring(channels: 2, rate: rate, seconds: 1)
        let silent = ring.levels(window: 0.4)
        expect(silent.peakDB == nil && silent.rmsDB == nil && silent.frames == 0, "levels of an empty ring are nil")
        let n = 48_000
        let a = (0..<n).map { Float(0.5 * sin(2 * Double.pi * 1000 * Double($0) / rate)) }
        let z = [Float](repeating: 0, count: n)
        a.withUnsafeBufferPointer { pa in z.withUnsafeBufferPointer { pz in ring.writePlanar([pa.baseAddress!, pz.baseAddress!], frames: n) } }
        ring.commit(frames: n, sampleTime: 0, unix: 1)
        let l = ring.levels(window: 0.4)
        expect(abs((l.peakDB ?? 0) - -6.0206) < 0.01, "sine peak \(l.peakDB) ~ -6.02 dB")
        expect(abs((l.rmsDB ?? 0) - -9.0309) < 0.01, "sine rms \(l.rmsDB) ~ -9.03 dB")
        expect(l.frames == 19_200, "levels window frames")
    }

    func put(_ r: Ring, _ v: Float, _ t: Double?, _ unix: Double, n: Int = 100) {
        let a = [Float](repeating: v, count: n)
        a.withUnsafeBufferPointer { p in r.writePlanar((0..<r.channels).map { _ in p.baseAddress! }, frames: n) }
        r.commit(frames: n, sampleTime: t, unix: unix)
    }
    func hole(_ h: CaptureHole?, _ at: Double, _ dur: Double, _ kind: String) -> Bool {
        guard let h else { return false }
        return abs(h.atS - at) < 1e-9 && abs(h.durMs - dur) < 1e-6 && h.kind == kind
    }

    // 5. Verbatim storage: a sample-time hole stores nothing; export inserts labelled silence; a backward jump
    //    keeps the earlier audio intact and is labelled as an overlap.
    do {
        let ring = Ring(channels: 1, rate: 1000, seconds: 10)
        put(ring, 1, 0, 10.0); put(ring, 2, 100, 10.1); put(ring, 3, 350, 10.35)  // 150-frame hole
        expect(ring.stats.gaps == 1 && abs(ring.stats.gapFrames - 150) < 1e-6, "sample-time gap counted (\(ring.stats.gaps), \(ring.stats.gapFrames))")
        expect(ring.available().total == 300, "audio stored verbatim: nothing written for the hole")
        let raw = ring.read(from: 0, to: 300)
        expect(raw.planar[0][199] == 2 && raw.planar[0][200] == 3 && raw.holes.isEmpty, "storage is edge to edge, never shifted")
        let s = ring.export(fromUnix: 10.0, toUnix: 10.45)
        expect(s.frames == 450 && s.planar[0][199] == 2 && s.planar[0][200] == 0 && s.planar[0][349] == 0 && s.planar[0][350] == 3,
               "export inserts silence for the hole (\(s.frames) frames)")
        expect(s.holes.count == 1 && hole(s.holes.first, 0.2, 150, "gap") && s.gapsInWindow == 1, "gap hole labelled at its clip time: \(s.holes)")
        let inside = ring.export(fromUnix: 10.25, toUnix: 10.4)
        expect(inside.frames == 50 && inside.holes.isEmpty && abs((inside.startUnix ?? 0) - 10.35) < 1e-9,
               "a window starting inside a hole starts at the next audio")
        expect(abs((ring.unix(ofFrame: 200) ?? 0) - 10.35) < 1e-9, "mapping is per segment across a gap")
        put(ring, 4, 450, 10.45)            // continuous
        put(ring, 5, 400, 10.50)            // sample clock jumps back 150 frames, wall time back 50 ms
        let st = ring.stats
        expect(st.reanchors == 1 && abs(st.overlapFrames - 50) < 1e-6 && st.gaps == 1, "backward jump: a reanchor with 50 overlap frames")
        let o = ring.export(fromUnix: 10.0, toUnix: 10.6)
        expect(o.frames == 650 && o.planar[0][450] == 4 && o.planar[0][549] == 4 && o.planar[0][550] == 5 && o.planar[0][649] == 5,
               "earlier audio intact after a backward jump (\(o.frames) frames)")
        expect(o.holes.count == 2 && hole(o.holes.last, 0.55, 50, "reanchor"), "overlap labelled reanchor: \(o.holes)")
    }

    // 5a. Wall-judged streams (tabs): sub-frame stamp noise is continuous, a jump under one chunk is a splice
    //     (not filled), one chunk or more is a gap (a dropped chunk is exactly one chunk).
    do {
        let ring = Ring(channels: 1, rate: 1000, seconds: 10)
        put(ring, 1, nil, 20.0); put(ring, 2, nil, 20.1004)    // 0.4 ms: stamp rounding
        put(ring, 3, nil, 20.22)                               // 19.6 ms late: splice
        put(ring, 4, nil, 20.82)                               // 500 ms late: gap
        let st = ring.stats
        expect(st.splices == 1 && st.gaps == 1 && ring.available().total == 400, "splice and gap counted (\(st.splices), \(st.gaps))")
        let s = ring.export(fromUnix: 20.0, toUnix: 21.0)
        expect(s.frames == 900 && s.planar[0][200] == 3 && s.planar[0][299] == 3 && s.planar[0][300] == 0
               && s.planar[0][799] == 0 && s.planar[0][800] == 4, "splice joined edge to edge, gap filled at export (\(s.frames))")
        expect(s.holes.map { $0.kind } == ["splice", "gap"] && abs(s.holes[0].durMs - 19.6) < 1e-6 && hole(s.holes.last, 0.3, 500, "gap"),
               "splice and gap holes: \(s.holes)")
        let d = Ring(channels: 1, rate: 1000, seconds: 10)
        put(d, 1, nil, 30.0); put(d, 2, nil, 30.2)
        expect(d.stats.gaps == 1 && d.stats.splices == 0, "a dropped chunk (exactly one chunk late) is a gap")
        put(ring, 5, nil, 20.92 + 100)                         // a hole longer than the ring
        let last = ring.exportLast(seconds: 0.2)
        expect(last.frames == 100 && last.planar[0][0] == 5 && last.planar[0][99] == 5, "huge gap keeps the new chunk intact")
    }

    // 5b. Quiet fill: a source that stops calling back keeps a linear, zero timeline; not counted as gaps.
    do {
        let ring = Ring(channels: 2, rate: 1000, seconds: 10)
        ring.fillQuiet(toUnix: 20.5, fromUnix: 20.0)  // nothing written yet: starts at fromUnix
        expect(ring.available().total == 500 && ring.stats.quietFrames == 500 && ring.stats.gaps == 0,
               "quiet fill from the open time (total \(ring.available().total), quiet \(ring.stats.quietFrames))")
        expect(abs((ring.unix(ofFrame: 250) ?? 0) - 20.25) < 1e-9, "quiet fill keeps the unix mapping")
        put(ring, 1, 1000, 20.5); put(ring, 1, 1100, 20.6)
        ring.fillQuiet(toUnix: 23.7, fromUnix: 0)  // 3 s quiet after real audio (sample clock ignored)
        expect(ring.available().total == 3700 && ring.stats.gaps == 0, "quiet fill after audio: total \(ring.available().total)")
        put(ring, 1, 5000, 23.78)  // resumes 80 ms after the fill ended: more real silence, filled at export
        let st = ring.stats
        expect(st.gaps == 0 && st.reanchors == 0 && abs(st.quietFrames - (500 + 3000 + 80)) < 1e-6 && ring.available().total == 3800,
               "resume after quiet is not a gap (gaps \(st.gaps), quiet \(st.quietFrames), total \(ring.available().total))")
        let s = ring.export(fromUnix: 20.0, toUnix: 23.88)
        expect(s.frames == 3880 && s.holes.isEmpty && s.planar[0][499] == 0 && s.planar[0][500] == 1 && s.planar[1][699] == 1
               && s.planar[0][700] == 0 && s.planar[0][3779] == 0 && s.planar[0][3780] == 1, "quiet stretches are unlabelled silence, audio intact")
        put(ring, 1, 5100, 23.88)
        put(ring, 1, 5300, 24.08)  // a real 100-frame hole after resuming: a gap again
        expect(ring.stats.gaps == 1, "gaps counted again after the resume")
        // A quiet fill that ran past the first real frame repeats wall time: labelled.
        let q = Ring(channels: 1, rate: 1000, seconds: 10)
        q.fillQuiet(toUnix: 30.5, fromUnix: 30.0)
        put(q, 1, 0, 30.45)
        let qs = q.export(fromUnix: 30.0, toUnix: 30.55)
        expect(q.stats.reanchors == 1 && qs.frames == 600 && hole(qs.holes.first, 0.5, 50, "reanchor"), "quiet overshoot labelled: \(qs.holes)")
    }

    // 5d. Rebuild (reanchor), format stall, a loss the extension reported.
    do {
        let ring = Ring(channels: 1, rate: 1000, seconds: 10)
        put(ring, 1, 5000, 40.0)
        ring.resetSampleClock()
        put(ring, 2, 0, 40.13)                 // a new aggregate: its sample clock restarts; 30 ms lost
        var s = ring.export(fromUnix: 40.0, toUnix: 40.23)
        expect(ring.stats.reanchors == 1 && s.frames == 230 && s.planar[0][129] == 0 && s.planar[0][130] == 2
               && hole(s.holes.first, 0.1, 30, "reanchor"), "rebuild is a reanchor hole, filled: \(s.holes)")
        ring.addMark(fromUnix: 40.15, toUnix: 40.16, kind: "loss", cause: "late")
        s = ring.export(fromUnix: 40.0, toUnix: 40.23)
        expect(s.holes.count == 2 && hole(s.holes.last, 0.15, 10, "loss") && s.holes.last?.cause == "late",
               "extension loss lands at its clip time: \(s.holes)")
        ring.stall(reason: "format changed", atUnix: 40.23)
        put(ring, 3, 100, 40.23)
        expect(ring.available().total == 200 && ring.stats.stallReason == "format changed", "nothing is published after a format stall")
        ring.clearStall()
        put(ring, 4, 900, 40.33)
        s = ring.export(fromUnix: 40.0, toUnix: 40.43)
        expect(ring.available().total == 300 && s.planar[0][330] == 4 && s.holes.map { $0.kind }.sorted() == ["format", "loss", "reanchor", "reanchor"],
               "after the stall clears the next audio is a reanchor: \(s.holes.map { $0.kind })")
        // Rate cross-check over a window of callbacks. Host stamps carry jitter (deterministic LCG, uniform):
        // +-1 ms at 32-frame buffers (0.67 ms per callback, where a one-interval 1 % check stalled on ~7 us), and
        // +-4 ms Bluetooth-like at 512 frames, over 3 s with 50 ppm drift: no stall. A 44.1 kHz delivery into a
        // 48 kHz ring (8.1 % slow on the device's own clock) stalls within two windows, and the 'format' hole
        // covers the audio published since the window that measured it.
        var seed: UInt64 = 0x9E37_79B9_7F4A_7C15
        func jitter(_ a: Double) -> Double {
            seed = seed &* 6364136223846793005 &+ 1442695040888963407
            return (Double(seed >> 11) / Double(1 << 53) * 2 - 1) * a
        }
        func feed(_ r: Ring, frames: Int, perSecond: Double, seconds: Double, jitterS: Double, t0: Double, f0: Double) -> (Double, Double) {
            var t = t0, f = f0
            let ones = [Float](repeating: 1, count: frames)
            while t < t0 + seconds {
                ones.withUnsafeBufferPointer { r.writePlanar([$0.baseAddress!], frames: frames) }
                let h = t + jitter(jitterS)
                r.commit(frames: frames, sampleTime: f, unix: 1000 + h, hostSeconds: h)
                t += Double(frames) / perSecond; f += Double(frames)
            }
            return (t, f)
        }
        let rj = Ring(channels: 1, rate: 48_000, seconds: 4)
        let (tj, fj) = feed(rj, frames: 32, perSecond: 48_000 * (1 + 50e-6), seconds: 3, jitterS: 0.001, t0: 100, f0: 0)
        expect(rj.stats.stallReason == nil && rj.stats.reanchors == 0, "+-1 ms host jitter at 32-frame buffers is not a rate change: \(rj.stats.stallReason ?? "none")")
        let rb = Ring(channels: 1, rate: 48_000, seconds: 4)
        _ = feed(rb, frames: 512, perSecond: 48_000, seconds: 3, jitterS: 0.004, t0: 100, f0: 0)
        expect(rb.stats.stallReason == nil, "+-4 ms Bluetooth-like jitter at 512 frames is not a rate change: \(rb.stats.stallReason ?? "none")")
        let before = rj.available().total
        _ = feed(rj, frames: 32, perSecond: 44_100, seconds: 1.5, jitterS: 0.001, t0: tj, f0: fj)
        let published = Double(rj.available().total - before) / 44_100
        let fh = rj.exportLast(seconds: 3).holes.first { $0.kind == "format" }
        expect((rj.stats.stallReason ?? "").contains("frames/s") && published > 0 && published <= 2 * Ring.rateWindow + 0.05
               && fh.map { $0.durMs >= published * 1000 - 50 } ?? false,
               "a 44.1 kHz delivery into a 48 kHz ring stalls within two windows (\(published) s published), its hole covers them: \(rj.stats.stallReason ?? "none"), \(fh.map { $0.durMs } ?? -1) ms")
        let j = jsonString(["h": s.holes.map { $0.json }])
        expect(j.contains("\"kind\":\"format\"") && j.contains("\"cause\":\"format changed\""), "holes serialise")
    }

    // 5e. Wall-clock step: placement follows the host clock, so audio already stored keeps its wall time; the
    //     step is a labelled reanchor. NTP-style slewing (a few us per commit) is followed without a break.
    do {
        let r = Ring(channels: 1, rate: 1000, seconds: 20)
        var off = 1000.0, h = 50.0, f = 0.0
        func step(_ n: Int) {
            let v = [Float](repeating: 1, count: n)
            v.withUnsafeBufferPointer { r.writePlanar([$0.baseAddress!], frames: n) }
            r.commit(frames: n, sampleTime: f, unix: h + off, hostSeconds: h)
            h += Double(n) / 1000; f += Double(n)
        }
        for _ in 0..<50 { step(10); off += 2e-6 }  // 0.5 s, slewing 0.2 ms/s
        let u0 = r.unix(ofFrame: 0) ?? 0
        expect(r.stats.reanchors == 0 && abs(u0 - 1050) < 0.001, "slew is followed, no break (frame 0 at \(u0))")
        // One late wall read (preemption between the clock reads) is not a step.
        off += 0.005; step(10); off -= 0.005
        for _ in 0..<5 { step(10) }
        expect(r.stats.reanchors == 0, "a one-commit wall-read outlier is not a step")
        off += 0.5  // the wall clock steps forward 500 ms
        for _ in 0..<44 { step(10) }
        let u1 = r.unix(ofFrame: 0) ?? 0
        let w = r.export(fromUnix: 1050, toUnix: 1051.5)
        let sh = w.holes.first { $0.kind == "reanchor" }
        expect(abs(u1 - u0) < 0.001, "a wall step does not move audio already stored (frame 0 \(u0) -> \(u1))")
        expect(r.stats.reanchors == 1 && sh.map { abs($0.atS - 0.57) < 0.002 && abs($0.durMs - 500) < 2 } ?? false
               && (sh?.cause ?? "").contains("wall clock stepped +500"),
               "a wall step is a labelled reanchor hole: \(w.holes.map { ($0.atS, $0.durMs, $0.cause ?? "") })")
        r.resetSampleClock(cause: "tap rebuilt on X")
        step(10)
        expect(r.exportLast(seconds: 0.2).holes.contains { $0.kind == "reanchor" && $0.cause == "tap rebuilt on X" }, "a rebuild's cause reaches its hole")
    }

    // 5f. Hole scope (shared protocol), tab downmix labels, level labels, play channel map.
    do {
        let r = Ring(channels: 1, rate: 1000, seconds: 5)
        put(r, 1, nil, 60.0); put(r, 1, nil, 60.1); put(r, 1, nil, 60.2)
        r.addMark(fromUnix: 60.05, toUnix: 60.15, kind: "loss", cause: "rate", scope: "source", source: "f1:3")
        r.addMark(fromUnix: 60.12, toUnix: 60.13, kind: "loss", cause: "late")
        let hs = r.export(fromUnix: 60.0, toUnix: 60.3).holes.map { $0.json }
        expect(hs.count == 2 && hs[0]["scope"] as? String == "source" && hs[0]["source"] as? String == "f1:3"
               && hs[1]["scope"] as? String == "stream" && hs[1]["source"] == nil, "holes carry scope and source: \(hs)")
        expect(TabStream.downmixedFrom([["channels": 6], ["channels": 2]], ringChannels: 2) == 6
               && TabStream.downmixedFrom([["channels": 2], ["channels": 1]], ringChannels: 2) == nil
               && TabStream.downmixedFrom([["channels": 8, "omitted": "rate"]], ringChannels: 2) == nil,
               "tab downmix label from the sources' channel counts (omitted sources excluded)")
        let m = Ring(channels: 1, rate: 1000, seconds: 5)
        put(m, 1, nil, 70.0); put(m, 1, nil, 70.1); put(m, 1, nil, 70.2)
        for k in 0..<4 {  // one source left out: a mark per 40 ms tick becomes one hole
            m.addMark(fromUnix: 70.0 + 0.04 * Double(k), toUnix: 70.04 + 0.04 * Double(k), kind: "loss", cause: "rate",
                      scope: "source", source: "0:2")
        }
        m.addMark(fromUnix: 70.165, toUnix: 70.17, kind: "loss", cause: "rate", scope: "source", source: "0:3")
        let mh = m.export(fromUnix: 70.0, toUnix: 70.3).holes
        expect(mh.count == 2 && abs(mh[0].durMs - 160) < 0.01 && mh[1].source == "0:3",
               "contiguous same-source marks merge, another source stays apart: \(mh.map { $0.json })")
        let np = TabStream.newestPerSource([["src": "a", "latency_ms": 90], ["src": "b", "latency_ms": 20],
                                            ["src": "a", "latency_ms": 30, "update": "latency"]])
        expect(np.count == 2 && np.compactMap { ($0["latency_ms"] as? NSNumber)?.doubleValue }.max() == 30,
               "a latency update replaces that source's old latency (not the history's max)")
        let a = levelLabels(["downmixed_from": 16, "channels_dropped": 0, "warning_levels": "w"])
        let b = levelLabels(["downmixed_from": NSNull(), "channels_dropped": 2])
        let c = levelLabels(["downmixed_from": NSNull(), "channels_dropped": 0, "upmixed_from": 1])
        let u = levelLabels([:])  // the stream did not say: unknown stays null, not 0
        expect(u["channels_dropped"] is NSNull && u["downmixed_from"] is NSNull, "unknown channels_dropped is null, not 0")
        expect(a["absolute_level_valid"] as? Bool == false && a["downmixed_from"] as? Int == 16 && a["warning_levels"] != nil
               && b["absolute_level_valid"] as? Bool == true && b["channels_dropped"] as? Int == 2
               && c["absolute_level_valid"] as? Bool == false && c["upmixed_from"] as? Int == 1, "level replies carry the mix labels")
        let rr = Ring(channels: 2, rate: 48_000, seconds: 2)
        let why = TapStream.rebuildMismatch(rate: 44_100, channels: 2, device: "AirPods", ring: rr)
        expect(TapStream.rebuildMismatch(rate: 48_000, channels: 2, device: "X", ring: rr) == nil
               && (why ?? "").contains("AirPods gives 44100.0 Hz") && (why ?? "").contains("reopen the stream")
               && TapStream.rebuildMismatch(rate: 48_000, channels: 16, device: "BH", ring: rr) != nil,
               "a rebuild onto another rate/width is refused with the reason: \(why ?? "nil")")
        if let why { rr.stall(reason: why, atUnix: 1) }
        expect(rr.stats.stallReason == why, "the refused rebuild stalls the ring with that reason")
        expect(TapStream.provisionalAfterIO(planProvisional: true, ioStarted: true) != nil
               && TapStream.provisionalAfterIO(planProvisional: true, ioStarted: false) == nil
               && TapStream.provisionalAfterIO(planProvisional: false, ioStarted: true) == nil,
               "a rebuild after IO start that is still provisional is refused, not counted")
        expect(!TapStream.noCallbackStall(now: 10, built: 0, lastCallback: 0, lastIdle: 9.9)
               && TapStream.noCallbackStall(now: 10, built: 0, lastCallback: 0, lastIdle: 7.5)
               && !TapStream.noCallbackStall(now: 10, built: 0, lastCallback: 9, lastIdle: 0),
               "an idle tap whose process just started IO is not stalled: the stall clock starts when the aggregate runs")
        let refused = TapStream.provisionalAfterIO(planProvisional: true, ioStarted: true)
        let n = TapStream.deviceReportTries
        expect(TapStream.ioStartStep(tries: nil, failure: refused) == .wait && TapStream.ioStartStep(tries: nil, failure: nil) == .wait
               && TapStream.ioStartStep(tries: 0, failure: refused) == .retry && TapStream.ioStartStep(tries: n - 1, failure: nil) == .retry
               && TapStream.ioStartStep(tries: n, failure: refused) == .keepMixdown && TapStream.ioStartStep(tries: n, failure: nil) == .keepMixdown
               && TapStream.ioStartStep(tries: n, failure: "AudioDeviceStart failed") == .daemon,
               "IO start: a listener waits for the retry chain; the chain retries, then keeps the mixdown (refused) or hands off")
        expect(playChannelMap(fileChannels: 1, deviceChannels: 4) == [0, 0, -1, -1]
               && playChannelMap(fileChannels: 2, deviceChannels: 3) == [0, 1, -1]
               && playChannelMap(fileChannels: 4, deviceChannels: 2) == [0, 1], "play channel map")
    }

    // 5c. Lease owner pid and browser id parsing.
    expect(Lease("smoke:123").pid == 123 && Lease("earshot-cli").pid == nil && Lease("a:b").pid == nil
           && Lease("x:0").pid == nil, "lease pid parsing")
    expect(!Lease("me:\(getpid())").ownerGone, "own pid is alive")
    expect(TabBridge.stableBrowserID("Ab3_-x") == "Ab3_-x" && TabBridge.stableBrowserID("a b") == nil
           && TabBridge.stableBrowserID("") == nil && TabBridge.stableBrowserID(5) == nil
           && TabBridge.stableBrowserID(String(repeating: "a", count: 65)) == nil, "browser_id validation")

    // 6. Tab binary frames.
    do {
        let planar: [[Float]] = [(0..<2048).map { Float($0) }, (0..<2048).map { -Float($0) }]
        let d = encodeAudioFrame(stream: 7, rate: 48_000, firstFrameUnixMs: 1_700_000_000_123.5, planar: planar)
        expect(d.count == 28 + 4 * 2048 * 2, "encoded frame size")
        let h = parseAudioFrame(d)
        expect(h.map { $0.stream == 7 && $0.rate == 48_000 && $0.channels == 2 && $0.frames == 2048
                       && abs($0.firstFrameUnix - 1_700_000_000.1235) < 1e-6 } ?? false, "parse a good frame")
        expect(parseAudioFrame(d.dropLast()) == nil, "one byte short is rejected")
        expect(parseAudioFrame(d + Data([0])) == nil, "one byte long is rejected")
        expect(parseAudioFrame(d.prefix(27)) == nil, "short header is rejected")
        expect(parseAudioFrame(Data()) == nil, "empty frame is rejected")
        var bad = Data(d); bad[0] ^= 1
        expect(parseAudioFrame(bad) == nil, "bad magic is rejected")
        bad = Data(d); bad[14] = 1
        expect(parseAudioFrame(bad) == nil, "nonzero reserved is rejected")
        bad = Data(d); bad[12] = 0; bad[13] = 0
        expect(parseAudioFrame(bad) == nil, "zero channels is rejected")
        bad = Data(d); bad[16] = 0xFF; bad[17] = 0xFF; bad[18] = 0xFF; bad[19] = 0xFF
        expect(parseAudioFrame(bad) == nil, "absurd frame count is rejected (no overflow)")
        let nan = encodeAudioFrame(stream: 1, rate: 48_000, firstFrameUnixMs: .nan, planar: planar)
        expect(parseAudioFrame(nan) == nil, "NaN time is rejected")
        // Ingest path: parsed frame into a ring comes out exactly.
        let ring = Ring(channels: 2, rate: 48_000, seconds: 1)
        if let h {
            d.withUnsafeBytes { raw in
                let f = raw.baseAddress!.advanced(by: 28)
                var tmp = [Float](repeating: 0, count: 4096)
                tmp.withUnsafeMutableBytes { $0.copyMemory(from: UnsafeRawBufferPointer(start: f, count: 4 * 4096)) }
                tmp.withUnsafeBufferPointer { p in ring.writePlanar([p.baseAddress!, p.baseAddress! + 2048], frames: 2048) }
            }
            ring.commit(frames: h.frames, sampleTime: nil, unix: h.firstFrameUnix)
            let s = ring.read(from: 0, to: 2048)
            expect(s.planar == planar, "frame payload lands planar and exact")
        }
    }

    // 6b. A pid: tap never widens to its bundle; an app: tap widens only when every process has a bundle id.
    do {
        let a = AudioProcess(object: 1, pid: 10, bundleID: "org.chromium.Chromium", name: "Chromium", playing: true)
        let h = AudioProcess(object: 2, pid: 11, bundleID: "org.chromium.Chromium.helper", name: "h", playing: true)
        let n = AudioProcess(object: 3, pid: 12, bundleID: "", name: "afplay", playing: true)
        expect(TapStream.tapBundleIDs([a], byBundle: false) == nil, "pid: tap is not widened to its bundle")
        expect(TapStream.tapBundleIDs([h, a, a], byBundle: true) == ["org.chromium.Chromium", "org.chromium.Chromium.helper"],
               "app: tap widens to its sorted unique bundle ids")
        expect(TapStream.tapBundleIDs([a, n], byBundle: true) == nil && TapStream.tapBundleIDs([], byBundle: true) == nil,
               "app: tap with a bundle-less process is not widened")
        // Responsible-pid grouping: a helper with an unrelated bundle id joins its responsible app (which itself
        // may do no audio), never by bundle widening; a process of another running app never joins.
        let g = AudioProcess(object: 4, pid: 13, bundleID: "com.apple.WebKit.GPU", name: "GPU", playing: true)
        let other = AudioProcess(object: 5, pid: 14, bundleID: "com.apple.WebKit.GPU", name: "GPU", playing: true)
        let cft = AudioProcess(object: 6, pid: 15, bundleID: "com.google.chrome.for.testing.helper", name: "h", playing: true)
        let resp: (pid_t) -> pid_t? = { [13: 20, 14: 99, 15: 30][$0] }
        let apps: (pid_t) -> (bundle: String, name: String)? = {
            [20: ("com.apple.Safari", "Safari"), 99: ("com.other.App", "Other"), 30: ("com.cmuxterm.app", "cmux")][$0] }
        let regular = { ["com.apple.Safari", "com.cmuxterm.app", "com.google.chrome.for.testing"] }
        let all = [a, h, g, other, cft]
        let m = matchProcesses("safari", pid: nil, in: all, responsible: resp, appOf: apps, regularApps: regular)
        expect(m.map { $0.pid } == [13] && m[0].responsibleFor == 20, "Safari's GPU helper joins app:safari; another app's does not")
        expect(TapStream.tapBundleIDs(m, byBundle: true) == nil, "a responsible helper stops bundle widening")
        expect(matchProcesses("com.cmuxterm.app", pid: nil, in: all, responsible: resp, appOf: apps, regularApps: regular).isEmpty,
               "a terminal does not claim an app it launched")
        expect(matchProcesses("", pid: 13, in: all, responsible: resp, appOf: apps, regularApps: regular).map { $0.pid } == [13],
               "pid: stays exact")
        // findProcesses(pid:) (one HAL translate) names the same process object as the full list (HAL reads only).
        let live = (try? listProcesses()) ?? []
        expect(live.prefix(5).allSatisfy { p in (try? findProcesses("", pid: p.pid))?.map { $0.object } == [p.object] }
               && (try? findProcesses("", pid: pid_t.max))?.isEmpty == true,
               "pid lookup by HAL translate matches the process list; an unknown pid finds nothing")
        // Mixdown clock: a process on BlackHole (48k) and AirPods in call mode (24k, default) clocks by BlackHole.
        let rates: [AudioObjectID: Double] = [1: 48000, 2: 24000, 3: 48000]
        let bt: Set<AudioObjectID> = [2]
        let pick = { (d: [AudioObjectID], def: AudioObjectID) in
            TapStream.mixdownClock(d, defaultOutput: def, rate: { rates[$0] ?? 0 }, bluetooth: { bt.contains($0) }) }
        expect(pick([1, 2], 2) == 1, "mixdown clock avoids a Bluetooth default output")
        expect(pick([1, 3], 3) == 3 && pick([3, 1], 1) == 1, "mixdown clock prefers the default output on a tie")
        expect(pick([2], 2) == 2, "a Bluetooth-only process keeps its device")
        // system: a native tap of the default output (2) misses a process playing to BlackHole (1); excluded ones,
        // ones on the default output and ones with no device do not count; a process on both counts its other device.
        let ms = TapStream.systemMissed([(10, [2]), (11, [1]), (12, [1]), (13, []), (14, [2, 3])], tapped: 2, excluded: [12])
        expect(ms.map { $0.pid } == [11, 14] && ms[0].devices == [1] && ms[1].devices == [3],
               "system misses exactly the processes playing to devices other than the tapped one")
        let tgt = { (p: [(pid: pid_t, devices: [AudioObjectID])], ex: Set<pid_t>) in TapStream.systemTarget(p, defaultOutput: 2, excluded: ex) }
        expect(tgt([(10, [2]), (13, [])], []) == 2 && tgt([], []) == 2, "all on (or none playing): native on the default output")
        expect(tgt([(10, [4]), (11, [4])], []) == 4, "all on one other device (a hidden USB output): native there")
        expect(tgt([(10, [2]), (11, [1])], []) == nil && tgt([(10, [4, 2])], []) == nil, "spread over devices: global mixdown")
        expect(tgt([(10, [2]), (11, [1])], [11]) == 2, "an excluded process does not move system off the default output")
        expect(responsiblePid(getpid()) != nil, "responsibility SPI resolves this process")
    }

    // 6c. One tap per output stream (G1): taps are the LAST aggregate input buffers in tap-list order, stream k lands in
    // ring channels [offset_k, offset_k + width_k). Untested live: no multi-stream output device on this Mac.
    do {
        let w = [2, 6, 2]
        expect(TapStream.tapChannelOffsets(w) == [0, 2, 8], "per-stream channel offsets")
        let ch = { (a: [Int]) in { (i: Int) in a[i] } }
        expect(TapStream.tapBufferStart(count: 1, channels: ch([2]), widths: [2], interleaved: true) == 0, "single tap")
        expect(TapStream.tapBufferStart(count: 2, channels: ch([2, 2]), widths: [2], interleaved: true) == 1,
               "single tap after a 2-ch duplex input: the last buffer")
        expect(TapStream.tapBufferStart(count: 4, channels: ch([1, 2, 6, 2]), widths: w, interleaved: true) == 1,
               "three stream taps after a duplex mic")
        expect(TapStream.tapBufferStart(count: 3, channels: ch([2, 6, 2]), widths: [2, 2], interleaved: true) == nil,
               "no matching run: nil (nothing written)")
        expect(TapStream.tapBufferStart(count: 3, channels: ch([2, -1, 2]), widths: [2, 2], interleaved: true) == nil,
               "a buffer without data never matches")
        expect(TapStream.tapBufferStart(count: 11, channels: { _ in 1 }, widths: w, interleaved: false) == 1, "non-interleaved")
        // End to end through writeTaps: value = 100*stream + channel-in-stream + frame/1000, mic buffer = -1.
        let frames = 4
        let widthsIn = [1] + w
        let abl = AudioBufferList.allocate(maximumBuffers: widthsIn.count)
        var mem: [UnsafeMutablePointer<Float>] = []
        defer { mem.forEach { $0.deallocate() }; free(abl.unsafeMutablePointer) }
        for (b, nch) in widthsIn.enumerated() {
            let p = UnsafeMutablePointer<Float>.allocate(capacity: frames * nch)
            for i in 0..<(frames * nch) { p[i] = b == 0 ? -1 : Float(100 * (b - 1) + i % nch) + Float(i / nch) / 1000 }
            mem.append(p)
            abl[b] = AudioBuffer(mNumberChannels: UInt32(nch), mDataByteSize: UInt32(4 * frames * nch), mData: p)
        }
        let ring = Ring(channels: 10, rate: 48_000, seconds: 1)
        let n = TapStream.writeTaps(abl, widths: w, interleaved: true, into: ring)
        ring.commit(frames: n ?? 0, sampleTime: nil, unix: nowUnix())
        let got = ring.read(from: 0, to: Int64(frames)).planar
        var ok = n == frames && got.count == 10
        for (k, off) in TapStream.tapChannelOffsets(w).enumerated() {
            for c in 0..<w[k] { for f in 0..<frames where ok { ok = got[off + c][f] == Float(100 * k + c) + Float(f) / 1000 } }
        }
        expect(ok, "writeTaps: each stream's channels land at its offset, frames in order, the mic is skipped")
    }

    // 6d. Event cursor: monotonic seq, epoch, resync when the epoch differs or the cursor fell off, filter, limit.
    do {
        let log = EventLog(capacity: 4)
        for i in 0..<3 { log.add(i == 1 ? "device" : "stream", "t\(i)") }
        let first = log.read(after: 0, epoch: nil, limit: 10, categories: nil)
        expect(first.resync != nil && first.events.count == 3 && first.lastSeq == 3, "events: a first call (no epoch) resyncs and gets the log")
        let cont = log.read(after: 1, epoch: log.epoch, limit: 10, categories: nil)
        expect(cont.resync == nil && cont.events.map { $0["seq"] as! Int64 } == [2, 3], "events: a cursor continues after its seq")
        expect(log.read(after: 0, epoch: "other", limit: 10, categories: nil).resync != nil, "events: another epoch resyncs")
        expect(log.read(after: 0, epoch: log.epoch, limit: 10, categories: ["device"]).events.map { $0["type"] as! String } == ["t1"],
               "events: category filter")
        let lim = log.read(after: 0, epoch: log.epoch, limit: 2, categories: nil)
        expect(lim.events.count == 2 && lim.more, "events: limit sets more")
        for i in 3..<7 { log.add("stream", "t\(i)") }  // 7 added, capacity 4: seqs 4...7 kept
        let lost = log.read(after: 2, epoch: log.epoch, limit: 10, categories: nil)
        expect(lost.resync != nil && lost.oldestSeq == 4 && lost.events.count == 4, "events: a cursor whose events were dropped resyncs")
        expect(log.read(after: 3, epoch: log.epoch, limit: 10, categories: nil).resync == nil, "events: a cursor just before the oldest continues")
        expect(log.read(after: 9, epoch: log.epoch, limit: 10, categories: nil).resync != nil, "events: a cursor ahead of the log resyncs")
    }

    // 7. JSON never carries NaN/inf.
    expect(jsonString(["a": Double.nan, "b": [Double.infinity, 1.5], "c": true, "d": 3, "e": Float.nan])
           == #"{"a":null,"b":[null,1.5],"c":true,"d":3,"e":null}"#, "jsonSafe: NaN/inf -> null, bools and ints kept")
    let parsed = try! JSONSerialization.jsonObject(with: Data(#"{"x":true}"#.utf8))
    expect(jsonString(parsed) == #"{"x":true}"#, "jsonSafe keeps parsed JSON bools")

    print(jsonString(["ok": failures == 0, "checks": checks, "failures": failures]))
    return failures
}
