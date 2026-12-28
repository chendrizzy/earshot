// Float32 WAV writer for ring snapshots.
import AVFoundation
import Foundation

/// Peak (dBFS, nil when digitally silent) and the fraction of frames where every channel is exactly zero.
func snapshotStats(_ planar: [[Float]]) -> (peakDB: Double?, silence: Double) {
    let frames = planar.first?.count ?? 0
    guard frames > 0 else { return (nil, 1) }
    var peak: Float = 0
    var zero = 0
    for f in 0..<frames {
        var silent = true
        for ch in planar { let v = abs(ch[f]); if v > peak { peak = v }; if v != 0 { silent = false } }
        if silent { zero += 1 }
    }
    let db: Double? = peak > 0 && peak.isFinite ? 20 * log10(Double(peak)) : nil
    return (db, Double(zero) / Double(frames))
}

public func writeWav(_ snap: Snapshot, rate: Double, to url: URL) throws -> [String: Any] {
    let channels = max(1, snap.planar.count)
    let frames = snap.frames
    let settings: [String: Any] = [
        AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: rate, AVNumberOfChannelsKey: channels,
        AVLinearPCMBitDepthKey: 32, AVLinearPCMIsFloatKey: true, AVLinearPCMIsNonInterleaved: false,
    ]
    try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    do {
        let file = try AVAudioFile(forWriting: url, settings: settings, commonFormat: .pcmFormatFloat32, interleaved: false)
        if frames > 0 {
            guard let buf = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(frames)) else {
                throw CaptureError("cannot allocate a \(frames)-frame buffer")
            }
            buf.frameLength = AVAudioFrameCount(frames)
            for (c, ch) in snap.planar.enumerated() { ch.withUnsafeBufferPointer { buf.floatChannelData![c].update(from: $0.baseAddress!, count: frames) } }
            try file.write(from: buf)
        }
    }  // file closes here
    let st = snapshotStats(snap.planar)
    return ["path": url.path, "frames": frames, "duration_s": Double(frames) / rate, "peak_dbfs": st.peakDB.map { $0 as Any } ?? NSNull(),
            "digital_silence_ratio": st.silence, "channels": channels, "sample_rate": rate]
}
