// swift-tools-version: 6.0
import Foundation
import PackageDescription

// Official Steinberg VST3 SDK (pluginterfaces, MIT), kept OUT of the repo tree; capture/vst3/fetch-sdk.sh pins it here.
let vst3SDK = Context.environment["EARSHOT_VST3_SDK"]
    ?? "\(Context.environment["HOME"] ?? "/nonexistent")/.cache/earshot/vst3sdk"
// SwiftPM does not track __has_include on an outside path: a build that could not see the SDK (absent, or a sandboxed
// shell) caches the stub and later builds keep it. Putting SDK presence in the flags makes any change recompile.
let vst3Present = FileManager.default.fileExists(atPath: vst3SDK + "/pluginterfaces/vst/ivstaudioprocessor.h")

let package = Package(
    name: "earshot-capture",
    platforms: [.macOS("14.2")],
    targets: [
        .target(
            name: "EarshotCapture",
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .executableTarget(
            name: "earshot-capture",
            dependencies: ["EarshotCapture"],
            exclude: ["Info.plist"],
            swiftSettings: [.swiftLanguageMode(.v5)],
            linkerSettings: [
                // Embed Info.plist so TCC can show NSAudioCaptureUsageDescription for a bare CLI.
                .unsafeFlags(["-Xlinker", "-sectcreate", "-Xlinker", "__TEXT", "-Xlinker", "__info_plist",
                              "-Xlinker", "Sources/earshot-capture/Info.plist"]),
            ]
        ),
        // offline AU render helper (spec v0.4 section 4): separate from the capture daemon, never linked into it
        // minimal CLAP host core in C; headers vendored in Vendor/clap (CLAP 1.2.2, MIT, see Vendor/clap/VENDORED.md)
        .target(
            name: "CClapHost",
            cSettings: [.headerSearchPath("../../Vendor/clap/include")]
        ),
        // minimal VST3 host core in C++ (VST3 host support). Without the SDK on the search path the target compiles
        // a stub whose calls report the missing SDK (__has_include in vst3_host.cpp), so nothing else breaks.
        .target(
            name: "CVst3Host",
            cxxSettings: [.unsafeFlags(["-I", vst3SDK]), .define("EARSHOT_VST3_SDK_SEEN", to: vst3Present ? "1" : "0")],
            linkerSettings: [.linkedFramework("CoreFoundation")]
        ),
        .executableTarget(
            name: "earshot-render",
            dependencies: ["CClapHost", "CVst3Host"],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
    ],
    cxxLanguageStandard: .cxx17
)
