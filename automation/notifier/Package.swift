// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "CompressVidNotifier",
    platforms: [.macOS(.v14)],
    targets: [
        .executableTarget(
            name: "CompressVidNotifier",
            path: "Sources/CompressVidNotifier"
        )
    ]
)
