import AppKit
import ApplicationServices
import AVFoundation
import CoreGraphics
import Speech

/// Reads and requests the four privacy permissions Freefall uses.
///
/// Screen Recording and Accessibility have no "not determined" state through these APIs, so
/// they report `.denied` until granted. Microphone and Speech Recognition use the real
/// tri-state status.
@MainActor
final class PermissionsManager: PermissionsProviding {

    init() {}

    func state(_ kind: PermissionKind) -> PermissionState {
        switch kind {
        case .screenRecording:
            return CGPreflightScreenCaptureAccess() ? .granted : .denied
        case .accessibility:
            return AXIsProcessTrusted() ? .granted : .denied
        case .microphone:
            return Self.state(of: AVCaptureDevice.authorizationStatus(for: .audio))
        case .speechRecognition:
            return Self.state(of: SFSpeechRecognizer.authorizationStatus())
        }
    }

    func request(_ kind: PermissionKind) async -> PermissionState {
        switch kind {
        case .screenRecording:
            if CGPreflightScreenCaptureAccess() { return .granted }
            // Shows the system alert the first time; later calls just return the current state.
            if CGRequestScreenCaptureAccess() { return .granted }
            openSystemSettings(.screenRecording)
            return .denied

        case .accessibility:
            if AXIsProcessTrusted() { return .granted }
            // The system shows its own dialog pointing the user to System Settings.
            // "AXTrustedCheckOptionPrompt" is the value of kAXTrustedCheckOptionPrompt (a mutable C global).
            let options = ["AXTrustedCheckOptionPrompt": true] as CFDictionary
            return AXIsProcessTrustedWithOptions(options) ? .granted : .denied

        case .microphone:
            let before = AVCaptureDevice.authorizationStatus(for: .audio)
            if before == .denied || before == .restricted {
                openSystemSettings(.microphone)
                return .denied
            }
            return Self.state(of: await SystemAuthorization.requestMicrophone())

        case .speechRecognition:
            let before = SFSpeechRecognizer.authorizationStatus()
            if before == .denied || before == .restricted {
                openSystemSettings(.speechRecognition)
                return .denied
            }
            return Self.state(of: await SystemAuthorization.requestSpeechRecognition())
        }
    }

    func openSystemSettings(_ kind: PermissionKind) {
        let anchor: String
        switch kind {
        case .screenRecording: anchor = "Privacy_ScreenCapture"
        case .accessibility: anchor = "Privacy_Accessibility"
        case .microphone: anchor = "Privacy_Microphone"
        case .speechRecognition: anchor = "Privacy_SpeechRecognition"
        }
        guard let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?\(anchor)") else { return }
        NSWorkspace.shared.open(url)
    }

    private static func state(of status: AVAuthorizationStatus) -> PermissionState {
        switch status {
        case .authorized: return .granted
        case .notDetermined: return .notDetermined
        case .denied, .restricted: return .denied
        @unknown default: return .denied
        }
    }

    private static func state(of status: SFSpeechRecognizerAuthorizationStatus) -> PermissionState {
        switch status {
        case .authorized: return .granted
        case .notDetermined: return .notDetermined
        case .denied, .restricted: return .denied
        @unknown default: return .denied
        }
    }
}

/// Async wrappers around the system authorization prompts, shared by `PermissionsManager`
/// and `SpeechListener`. Each asks only when the user hasn't decided yet and otherwise
/// returns the current status without showing anything.
///
/// The app bundle must declare `NSMicrophoneUsageDescription` and
/// `NSSpeechRecognitionUsageDescription`, or macOS terminates the process on request.
enum SystemAuthorization {

    static func requestSpeechRecognition() async -> SFSpeechRecognizerAuthorizationStatus {
        let current = SFSpeechRecognizer.authorizationStatus()
        guard current == .notDetermined else { return current }
        // The handler runs on an arbitrary queue; resuming a continuation from any thread is fine.
        return await withCheckedContinuation { continuation in
            SFSpeechRecognizer.requestAuthorization { status in
                continuation.resume(returning: status)
            }
        }
    }

    static func requestMicrophone() async -> AVAuthorizationStatus {
        let current = AVCaptureDevice.authorizationStatus(for: .audio)
        guard current == .notDetermined else { return current }
        _ = await AVCaptureDevice.requestAccess(for: .audio)
        return AVCaptureDevice.authorizationStatus(for: .audio)
    }
}
