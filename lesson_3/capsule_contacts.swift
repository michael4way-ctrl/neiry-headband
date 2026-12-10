import AppKit
import ScreenCaptureKit
import Vision

// Chimera shows impedance in its window header and omits it from session.h5.
@available(macOS 14.0, *)
func headerLines() async throws -> [String] {
    let windows = try await SCShareableContent.excludingDesktopWindows(true, onScreenWindowsOnly: false).windows
    guard let window = windows.first(where: {
        $0.owningApplication?.bundleIdentifier == "com.brainbit.CapsuleChimera"
            && $0.windowLayer == 0 && $0.title?.hasPrefix("v") == true
    }) else { return [] }

    let config = SCStreamConfiguration()
    let rect = CGRect(x: 0, y: 0, width: window.frame.width, height: min(205, window.frame.height))
    config.sourceRect = rect
    config.width = Int(rect.width * 2)
    config.height = Int(rect.height * 2)
    config.ignoreShadowsSingleWindow = true
    let filter = SCContentFilter(desktopIndependentWindow: window)
    let image: CGImage = try await withCheckedThrowingContinuation { continuation in
        SCScreenshotManager.captureImage(contentFilter: filter, configuration: config) { image, error in
            if let image { continuation.resume(returning: image) }
            else { continuation.resume(throwing: error ?? CocoaError(.fileReadUnknown)) }
        }
    }
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = false
    try VNImageRequestHandler(cgImage: image).perform([request])
    return (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }
}

func readings(_ lines: [String]) -> [String: String] {
    var values: [String: String] = [:]
    for line in lines {
        let parts = line.components(separatedBy: ":")
        guard parts.count == 2 else { continue }
        let name = parts[0].replacingOccurrences(of: "0", with: "O")
        guard ["T3", "T4", "O1", "O2"].contains(name) else { continue }
        let words = parts[1].lowercased().split(whereSeparator: { $0.isWhitespace })
        if words == ["infinity"] || words == ["∞"] {
            values[name] = "inf"
        } else if words.count == 2, ["kohm", "k0hm"].contains(words[1]),
                  let number = Double(words[0]), number.isFinite, number >= 0 {
            values[name] = String(number)
        }
    }
    return values
}

_ = NSApplication.shared
guard CommandLine.arguments.count == 2, CGPreflightScreenCaptureAccess() else { exit(1) }
if #available(macOS 14.0, *) {
    let serial = CommandLine.arguments[1]
    var previousDuration: String?
    while getppid() != 1 {
        let lines = (try? await headerLines()) ?? []
        if lines.contains("Serial: \(serial)"), lines.contains("Is Connected: true"),
           let duration = lines.first(where: { $0.hasPrefix("Session Duration:") }),
           duration != previousDuration {
            let json = try JSONSerialization.data(withJSONObject: readings(lines))
            FileHandle.standardOutput.write(json + Data([10]))
            previousDuration = duration
        }
        try await Task.sleep(nanoseconds: 1_500_000_000)
    }
}
