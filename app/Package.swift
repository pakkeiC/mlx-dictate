// swift-tools-version: 5.10
import PackageDescription

let package = Package(
    name: "MLXDictate",
    platforms: [
        .macOS(.v14),
    ],
    products: [
        .executable(name: "MLXDictate", targets: ["MLXDictate"]),
    ],
    targets: [
        .executableTarget(
            name: "MLXDictate",
            path: "Sources/MLXDictate",
            linkerSettings: [
                .linkedFramework("AppKit"),
                .linkedFramework("AVFoundation"),
                .linkedFramework("AudioToolbox"),
                .linkedFramework("CoreAudio"),
                .linkedFramework("Carbon"),
                .linkedFramework("ApplicationServices"),
                .linkedFramework("CryptoKit"),
                .linkedFramework("SwiftUI"),
            ]
        ),
    ]
)
