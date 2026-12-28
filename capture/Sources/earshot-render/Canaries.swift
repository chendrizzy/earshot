// Test Audio Units for the render harness gate (spec v0.4 section 4). Registered IN-PROCESS only, with
// AUAudioUnit.registerSubclass, when earshot-render is given --canaries: nothing is installed in any plug-in folder.
// Manufacturer 'Ersh', type 'aufx'. Each canary carries one known defect the harness must catch:
//   cbsz  block-size-dependent: delays by the first render call's frame count (latency varies with block size)
//   clik  click-injecting: adds +0.01 to the first sample of every render call
//   ltcy  latency-misreporting: delays 64 samples, reports latency 0
//   hang  never returns from render
//   crsh  aborts in render
//   nans  emits NaN every 4800 samples
// Clean helpers (not defects): tanh (y = tanh(2x), the Phase 5 distortion DUT), smth (control-rate smoothed gain:
// a legitimate block-size difference under automation, the classifier's negative), rlfo (free-running tremolo with
// a random start phase: the run-to-run floor procedure's nondeterministic plugin).

import AVFoundation
import AudioToolbox
import Foundation

let canaryKinds = ["cbsz", "clik", "ltcy", "hang", "crsh", "nans", "tanh", "smth", "rlfo"]
let tanhDrive: Float = 2  // the Phase 5 expected H3/H5 are integrals at this drive

final class CanaryState {
    var kind = ""
    var rate = 48000.0
    var gainTarget: AUValue = 1
    var gain: Float = 1
    var delay = 0           // samples; cbsz sets it on the first render call
    var ring: [[Float]] = []
    var w = 0
    var sampleCount = 0
    var phase = 0.0
    var scratch: [UnsafeMutablePointer<Float>] = []
}

final class CanaryAU: AUAudioUnit {
    private var inBus: AUAudioUnitBusArray!
    private var outBus: AUAudioUnitBusArray!
    private let st = CanaryState()

    override init(componentDescription: AudioComponentDescription, options: AudioComponentInstantiationOptions = []) throws {
        try super.init(componentDescription: componentDescription, options: options)
        st.kind = fourStr(componentDescription.componentSubType)
        let fmt = AVAudioFormat(standardFormatWithSampleRate: 48000, channels: 2)!
        inBus = AUAudioUnitBusArray(audioUnit: self, busType: .input, busses: [try AUAudioUnitBus(format: fmt)])
        outBus = AUAudioUnitBusArray(audioUnit: self, busType: .output, busses: [try AUAudioUnitBus(format: fmt)])
        let gain = AUParameterTree.createParameter(withIdentifier: "gain", name: "Gain", address: 0, min: 0, max: 2,
                                                   unit: .linearGain, unitName: nil,
                                                   flags: [.flag_IsReadable, .flag_IsWritable], valueStrings: nil,
                                                   dependentParameters: nil)
        gain.value = 1
        let tree = AUParameterTree.createTree(withChildren: [gain])
        let s = st
        tree.implementorValueObserver = { _, v in s.gainTarget = v }
        tree.implementorValueProvider = { _ in s.gainTarget }
        parameterTree = tree
    }

    override var inputBusses: AUAudioUnitBusArray { inBus }
    override var outputBusses: AUAudioUnitBusArray { outBus }
    override var channelCapabilities: [NSNumber]? { [2, 2, 1, 1] }
    // ltcy lies (reports 0); cbsz reports its real, block-size-dependent delay
    override var latency: TimeInterval { st.kind == "cbsz" ? Double(st.delay) / st.rate : 0 }

    override func allocateRenderResources() throws {
        try super.allocateRenderResources()
        st.rate = outBus[0].format.sampleRate
        let ch = Int(outBus[0].format.channelCount)
        st.ring = Array(repeating: Array(repeating: 0, count: 1 << 17), count: ch)
        st.scratch = (0..<ch).map { _ in UnsafeMutablePointer<Float>.allocate(capacity: Int(maximumFramesToRender)) }
        reset()
    }

    override func deallocateRenderResources() {
        st.scratch.forEach { $0.deallocate() }
        st.scratch = []
        super.deallocateRenderResources()
    }

    override func reset() {
        for c in st.ring.indices { st.ring[c].withUnsafeMutableBufferPointer { $0.update(repeating: 0) } }
        st.w = 0
        st.sampleCount = 0
        st.delay = st.kind == "ltcy" ? 64 : 0
        st.gain = Float(st.gainTarget)
        st.phase = st.kind == "rlfo" ? Double.random(in: 0..<(2 * .pi)) : 0  // free-running: not reset to a known phase
    }

    override var internalRenderBlock: AUInternalRenderBlock {
        let s = st
        return { _, ts, frameCount, _, out, _, pull in
            guard let pull = pull else { return kAudioUnitErr_NoConnection }
            let list = UnsafeMutableAudioBufferListPointer(out)
            for c in 0..<list.count where list[c].mData == nil { list[c].mData = UnsafeMutableRawPointer(s.scratch[c]) }
            var flags = AudioUnitRenderActionFlags()
            let status = pull(&flags, ts, frameCount, 0, out)
            if status != noErr { return status }
            let n = Int(frameCount)
            switch s.kind {
            case "hang":
                while true { usleep(100_000) }
            case "crsh":
                abort()
            case "cbsz", "ltcy":
                if s.delay == 0 { s.delay = n }  // the bug: one buffer of latency, sized by the first call
                let mask = (1 << 17) - 1
                for c in 0..<list.count {
                    let x = list[c].mData!.assumingMemoryBound(to: Float.self)
                    for i in 0..<n {
                        s.ring[c][(s.w + i) & mask] = x[i]
                        x[i] = s.ring[c][(s.w + i - s.delay) & mask]
                    }
                }
                s.w = (s.w + n) & mask
            case "clik":
                for c in 0..<list.count { list[c].mData!.assumingMemoryBound(to: Float.self)[0] += 0.01 }
            case "nans":
                for c in 0..<list.count {
                    let x = list[c].mData!.assumingMemoryBound(to: Float.self)
                    for i in 0..<n where (s.sampleCount + i) % 4800 == 100 { x[i] = .nan }
                }
            case "tanh":
                for c in 0..<list.count {
                    let x = list[c].mData!.assumingMemoryBound(to: Float.self)
                    for i in 0..<n { x[i] = tanhf(tanhDrive * x[i]) }
                }
            case "smth":
                // control-rate smoother: one update per render call (10 ms time constant), linear across the call
                let g0 = s.gain
                let g1 = g0 + (Float(s.gainTarget) - g0) * Float(1 - exp(-Double(n) / (0.01 * s.rate)))
                for c in 0..<list.count {
                    let x = list[c].mData!.assumingMemoryBound(to: Float.self)
                    for i in 0..<n { x[i] *= g0 + (g1 - g0) * Float(i + 1) / Float(n) }
                }
                s.gain = g1
            case "rlfo":
                let dph = 2 * Double.pi * 3 / s.rate
                for i in 0..<n {
                    let g = Float(1 - 0.25 * (1 + sin(s.phase + dph * Double(i))))
                    for c in 0..<list.count { list[c].mData!.assumingMemoryBound(to: Float.self)[i] *= g }
                }
                s.phase = (s.phase + dph * Double(n)).truncatingRemainder(dividingBy: 2 * .pi)
            default:
                break
            }
            s.sampleCount += n
            return noErr
        }
    }
}

func registerCanaries() {
    for k in canaryKinds {
        let d = AudioComponentDescription(componentType: fourCC("aufx"), componentSubType: fourCC(k),
                                          componentManufacturer: fourCC("Ersh"), componentFlags: 0, componentFlagsMask: 0)
        AUAudioUnit.registerSubclass(CanaryAU.self, as: d, name: "earshot: canary \(k)", version: 1)
    }
}
