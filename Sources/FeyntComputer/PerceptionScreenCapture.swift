import AppKit
import CoreImage
import CoreMedia
import CoreVideo
import FeyntComputerCore
import ImageIO
import ScreenCaptureKit

/// Screenshots for observations.
///
/// While enabled, a low-rate ScreenCaptureKit stream of the target display keeps the newest
/// frame at hand, so a screenshot is usually just "encode the latest frame". When no frame
/// newer than the request exists within one frame interval, a one-shot capture is used
/// instead. Freefall's own windows (panel, overlay) are excluded from every capture. The
/// stream is stopped after a period without screenshot requests and restarted on demand.
///
/// Callers must check Screen Recording permission first; this type never prompts.
@MainActor
final class PerceptionScreenCapture {
    private struct StreamKey: Equatable {
        var displayID: CGDirectDisplayID
        var width: Int
        var height: Int
    }

    private struct CaptureTarget {
        var display: SCDisplay
        var excludedApps: [SCRunningApplication]
    }

    private static let framesPerSecond: Int32 = 5
    private static let frameIntervalNanos: UInt64 = 1_000_000_000 / UInt64(framesPerSecond)
    /// How long past one frame interval to wait for a frame newer than the request.
    private static let freshnessSlackNanos: UInt64 = 60_000_000
    private static let idleTimeout: Duration = .seconds(120)
    private static let restartBackoff: TimeInterval = 3
    /// Minimum spacing of shareable-content refreshes while Freefall's own app isn't listed yet.
    private static let contentRefreshInterval: TimeInterval = 2

    private let frames = PerceptionFrameStore()
    private let encoder = PerceptionJPEGEncoder()
    private let sampleQueue = DispatchQueue(label: "app.freefall.perception.frames", qos: .userInitiated)
    private let ownPID = ProcessInfo.processInfo.processIdentifier

    private var isEnabled = false
    private var stream: SCStream?
    private var streamOutput: PerceptionStreamOutput?
    private var streamKey: StreamKey?
    /// The stream configuration being started or running; nil when none is wanted.
    private var requestedKey: StreamKey?
    private var generation: UInt64 = 0
    /// Serializes stream start/stop so they never interleave across suspension points.
    private var lifecycleTask: Task<Void, Never>?
    private var idleTask: Task<Void, Never>?
    private var lastFailure: (key: StreamKey, uptime: TimeInterval)?

    private var content: SCShareableContent?
    private var ownApp: SCRunningApplication?
    private var contentUptime: TimeInterval = 0
    private var contentTask: Task<Void, Never>?

    /// Allows the background stream. Screenshots work without it (one-shot captures).
    func start() {
        isEnabled = true
    }

    func stop() {
        isEnabled = false
        requestedKey = nil
        idleTask?.cancel()
        idleTask = nil
        enqueueLifecycle { await $0.tearDownStream() }
    }

    /// Starts the stream for a display ahead of the first screenshot request.
    func prepare(displayID: CGDirectDisplayID, canvas: Canvas) {
        guard isEnabled else { return }
        ensureStream(Self.key(displayID: displayID, canvas: canvas))
        scheduleIdleStop()
    }

    /// Display configuration changed: shareable content (display list) must be fetched again.
    func invalidateDisplays() {
        content = nil
    }

    /// A JPEG of `displayID` at exactly `canvas.size`, reflecting the screen no earlier than
    /// `notBefore` (a `DispatchTime` uptime in nanoseconds). Nil if capture fails.
    func jpeg(displayID: CGDirectDisplayID, canvas: Canvas, notBefore: UInt64) async -> Data? {
        let key = Self.key(displayID: displayID, canvas: canvas)
        if isEnabled {
            ensureStream(key)
            scheduleIdleStop()
        }
        if streamKey == key, stream != nil {
            let deadline = notBefore + Self.frameIntervalNanos + Self.freshnessSlackNanos
            if let frame = await frames.freshFrame(notBefore: notBefore, deadline: deadline, generation: generation) {
                let encoder = self.encoder
                let size = canvas.size
                let data = await Task.detached(priority: .userInitiated) {
                    encoder.jpeg(from: frame.buffer, size: size)
                }.value
                if let data { return data }
            }
        }
        guard !Task.isCancelled else { return nil }
        return await captureOnce(key)
    }

    // MARK: - One-shot capture

    private func captureOnce(_ key: StreamKey) async -> Data? {
        guard let target = await captureTarget(for: key.displayID) else { return nil }
        let filter = SCContentFilter(display: target.display, excludingApplications: target.excludedApps, exceptingWindows: [])
        let configuration = Self.configuration(for: key, streaming: false)
        do {
            let image = PerceptionImageBox(image: try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: configuration))
            let encoder = self.encoder
            return await Task.detached(priority: .userInitiated) { encoder.jpeg(from: image.image) }.value
        } catch {
            return nil
        }
    }

    // MARK: - Shareable content

    private func captureTarget(for displayID: CGDirectDisplayID) async -> CaptureTarget? {
        let now = ProcessInfo.processInfo.systemUptime
        let missingSelf = ownApp == nil && now - contentUptime >= Self.contentRefreshInterval
        if let target = cachedTarget(for: displayID), !missingSelf { return target }
        await refreshContent()
        return cachedTarget(for: displayID)
    }

    private func cachedTarget(for displayID: CGDirectDisplayID) -> CaptureTarget? {
        guard let display = content?.displays.first(where: { $0.displayID == displayID }) else { return nil }
        return CaptureTarget(display: display, excludedApps: ownApp.map { [$0] } ?? [])
    }

    /// Fetches the display and app lists; concurrent callers share one request.
    private func refreshContent() async {
        if let pending = contentTask {
            await pending.value
            return
        }
        let task = Task { [weak self] in
            let fresh = try? await SCShareableContent.excludingDesktopWindows(true, onScreenWindowsOnly: false)
            self?.applyContent(fresh)
        }
        contentTask = task
        await task.value
        contentTask = nil
    }

    private func applyContent(_ fresh: SCShareableContent?) {
        contentUptime = ProcessInfo.processInfo.systemUptime
        guard let fresh else { return }
        content = fresh
        if let me = fresh.applications.first(where: { $0.processID == ownPID }) {
            ownApp = me
        }
    }

    // MARK: - Stream lifecycle

    private func ensureStream(_ key: StreamKey) {
        guard isEnabled, requestedKey != key else { return }
        if let lastFailure, lastFailure.key == key,
           ProcessInfo.processInfo.systemUptime - lastFailure.uptime < Self.restartBackoff {
            return
        }
        requestedKey = key
        enqueueLifecycle { await $0.startStream(key) }
    }

    private func enqueueLifecycle(_ operation: @escaping @MainActor (PerceptionScreenCapture) async -> Void) {
        let previous = lifecycleTask
        lifecycleTask = Task { [weak self] in
            await previous?.value
            guard let self else { return }
            await operation(self)
        }
    }

    private func startStream(_ key: StreamKey) async {
        // Superseded by a newer request, or stopped, while queued.
        guard isEnabled, requestedKey == key else { return }
        if streamKey == key, stream != nil { return }
        await tearDownStream()
        guard let target = await captureTarget(for: key.displayID) else {
            recordFailure(key)
            return
        }
        guard isEnabled, requestedKey == key else { return }

        generation &+= 1
        let generation = self.generation
        frames.begin(generation: generation)
        let output = PerceptionStreamOutput(store: frames, generation: generation) { [weak self] stoppedGeneration in
            Task { @MainActor [weak self] in self?.streamDidStop(generation: stoppedGeneration) }
        }
        let filter = SCContentFilter(display: target.display, excludingApplications: target.excludedApps, exceptingWindows: [])
        let newStream = SCStream(filter: filter, configuration: Self.configuration(for: key, streaming: true), delegate: output)
        do {
            try newStream.addStreamOutput(output, type: .screen, sampleHandlerQueue: sampleQueue)
            try await newStream.startCapture()
        } catch {
            frames.invalidate(generation: generation)
            recordFailure(key)
            return
        }
        stream = newStream
        streamOutput = output
        streamKey = key
        lastFailure = nil
        // stop() ran while starting. (A newer request is already queued behind us and will replace it.)
        if !isEnabled { await tearDownStream() }
    }

    private func recordFailure(_ key: StreamKey) {
        lastFailure = (key, ProcessInfo.processInfo.systemUptime)
        if requestedKey == key { requestedKey = nil }
    }

    private func tearDownStream() async {
        guard let stream else { return }
        let output = streamOutput
        self.stream = nil
        streamOutput = nil
        streamKey = nil
        frames.invalidate(generation: generation)
        // Throws if the stream already stopped on its own; either way it is gone.
        try? await stream.stopCapture()
        withExtendedLifetime(output) {}
    }

    /// The stream stopped with an error (display gone, permission revoked, …). It is restarted
    /// lazily by the next request.
    private func streamDidStop(generation stoppedGeneration: UInt64) {
        guard stoppedGeneration == generation, stream != nil else { return }
        // Back off before restarting the same configuration, in case the cause persists.
        if let streamKey { lastFailure = (streamKey, ProcessInfo.processInfo.systemUptime) }
        stream = nil
        streamOutput = nil
        streamKey = nil
        requestedKey = nil
        frames.invalidate(generation: stoppedGeneration)
    }

    private func scheduleIdleStop() {
        idleTask?.cancel()
        idleTask = Task { [weak self] in
            try? await Task.sleep(for: Self.idleTimeout)
            guard !Task.isCancelled, let self else { return }
            self.requestedKey = nil
            self.enqueueLifecycle { await $0.tearDownStream() }
        }
    }

    private static func key(displayID: CGDirectDisplayID, canvas: Canvas) -> StreamKey {
        StreamKey(displayID: displayID,
                  width: max(1, Int(canvas.size.width.rounded())),
                  height: max(1, Int(canvas.size.height.rounded())))
    }

    private static func configuration(for key: StreamKey, streaming: Bool) -> SCStreamConfiguration {
        let configuration = SCStreamConfiguration()
        // ScreenCaptureKit scales to the canvas size on the GPU.
        configuration.width = key.width
        configuration.height = key.height
        configuration.pixelFormat = kCVPixelFormatType_32BGRA
        configuration.colorSpaceName = CGColorSpace.sRGB
        configuration.showsCursor = true
        configuration.capturesAudio = false
        if streaming {
            configuration.queueDepth = 3
            configuration.minimumFrameInterval = CMTime(value: 1, timescale: framesPerSecond)
        }
        return configuration
    }
}

// MARK: - Frame store

/// Sendable wrapper for handing a frame to a background encoding task.
struct PerceptionPixelBufferBox: @unchecked Sendable {
    let buffer: CVPixelBuffer
}

/// Sendable wrapper for an immutable captured image.
private struct PerceptionImageBox: @unchecked Sendable {
    let image: CGImage
}

/// The newest stream frame, plus "a stream callback arrived" signalling for freshness waits.
/// Written on the sample queue, read from the main actor; all state is guarded by `lock`.
final class PerceptionFrameStore: @unchecked Sendable {
    private let lock = NSLock()
    /// The stream whose frames are accepted; 0 = none.
    private var generation: UInt64 = 0
    private var frame: CVPixelBuffer?
    /// Uptime (ns) of the newest callback that proves `frame` is current (a new frame or an idle tick).
    private var confirmedAt: UInt64 = 0
    private var waiters: [UInt64: CheckedContinuation<Void, Never>] = [:]
    private var nextWaiterID: UInt64 = 0

    /// A new stream is starting: drop the old frame and accept only this stream's callbacks.
    func begin(generation: UInt64) {
        let pending = lock.withLock { () -> [CheckedContinuation<Void, Never>] in
            self.generation = generation
            frame = nil
            confirmedAt = 0
            return takeWaiters()
        }
        pending.forEach { $0.resume() }
    }

    /// The stream ended: release its frame (and its IOSurface) right away.
    func invalidate(generation: UInt64) {
        let pending = lock.withLock { () -> [CheckedContinuation<Void, Never>] in
            guard self.generation == generation else { return [] }
            self.generation = 0
            frame = nil
            confirmedAt = 0
            return takeWaiters()
        }
        pending.forEach { $0.resume() }
    }

    func record(generation: UInt64, status: SCFrameStatus, pixelBuffer: CVPixelBuffer?) {
        let now = DispatchTime.now().uptimeNanoseconds
        let pending = lock.withLock { () -> [CheckedContinuation<Void, Never>] in
            guard generation == self.generation, generation != 0 else { return [] }
            switch status {
            case .complete:
                guard let pixelBuffer else { return [] }
                frame = pixelBuffer
            case .idle:
                // Nothing changed since the previous frame, so it is still accurate.
                guard frame != nil else { return [] }
            default:
                // Blank, suspended, started, stopped: no trustworthy picture.
                return []
            }
            confirmedAt = now
            return takeWaiters()
        }
        pending.forEach { $0.resume() }
    }

    /// The newest frame of `generation` if a callback after `notBefore` vouches for it, waiting
    /// for the next callback until `deadline` if necessary.
    func freshFrame(notBefore: UInt64, deadline: UInt64, generation: UInt64) async -> PerceptionPixelBufferBox? {
        while true {
            let (current, alive) = lock.withLock { () -> (CVPixelBuffer?, Bool) in
                let alive = self.generation == generation && generation != 0
                return (alive && confirmedAt >= notBefore ? frame : nil, alive)
            }
            if let current { return PerceptionPixelBufferBox(buffer: current) }
            let now = DispatchTime.now().uptimeNanoseconds
            guard alive, now < deadline, !Task.isCancelled else { return nil }
            await waitForCallback(notBefore: notBefore, generation: generation, timeoutNanos: deadline - now)
        }
    }

    /// Suspends until the next stream callback, the timeout, or cancellation.
    private func waitForCallback(notBefore: UInt64, generation: UInt64, timeoutNanos: UInt64) async {
        let id = lock.withLock { () -> UInt64 in
            nextWaiterID &+= 1
            return nextWaiterID
        }
        await withTaskCancellationHandler {
            await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
                let resumeNow = lock.withLock { () -> Bool in
                    // Re-check under the lock: a callback (or a stream change) may have landed since
                    // the caller looked, and a cancellation handler that already ran found nothing to resume.
                    if Task.isCancelled || confirmedAt >= notBefore || self.generation != generation { return true }
                    waiters[id] = continuation
                    return false
                }
                if resumeNow {
                    continuation.resume()
                    return
                }
                let delay = DispatchTimeInterval.nanoseconds(Int(min(timeoutNanos, UInt64(Int.max))))
                DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + delay) { [weak self] in
                    self?.resumeWaiter(id)
                }
            }
        } onCancel: {
            self.resumeWaiter(id)
        }
    }

    private func resumeWaiter(_ id: UInt64) {
        let continuation = lock.withLock { waiters.removeValue(forKey: id) }
        continuation?.resume()
    }

    /// Call with `lock` held.
    private func takeWaiters() -> [CheckedContinuation<Void, Never>] {
        guard !waiters.isEmpty else { return [] }
        let pending = Array(waiters.values)
        waiters.removeAll()
        return pending
    }
}

// MARK: - Stream output

/// Receives stream callbacks on the sample queue and forwards frames to the store.
private final class PerceptionStreamOutput: NSObject, SCStreamOutput, SCStreamDelegate, @unchecked Sendable {
    private let store: PerceptionFrameStore
    private let generation: UInt64
    private let onStop: @Sendable (UInt64) -> Void

    init(store: PerceptionFrameStore, generation: UInt64, onStop: @escaping @Sendable (UInt64) -> Void) {
        self.store = store
        self.generation = generation
        self.onStop = onStop
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .screen, CMSampleBufferIsValid(sampleBuffer),
              let attachments = CMSampleBufferGetSampleAttachmentsArray(sampleBuffer, createIfNecessary: false)
                as? [[SCStreamFrameInfo: Any]],
              let rawStatus = attachments.first?[.status] as? Int,
              let status = SCFrameStatus(rawValue: rawStatus) else { return }
        let pixelBuffer = status == .complete ? CMSampleBufferGetImageBuffer(sampleBuffer) : nil
        store.record(generation: generation, status: status, pixelBuffer: pixelBuffer)
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        onStop(generation)
    }
}

// MARK: - JPEG encoding

/// Converts frames to JPEG with one shared CIContext. Thread-safe; used from background tasks.
final class PerceptionJPEGEncoder: @unchecked Sendable {
    private static let quality: CGFloat = 0.55

    private let context = CIContext(options: [.cacheIntermediates: false])
    private let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)

    /// Renders a BGRA frame at exactly `size` pixels (scaling if the frame differs) and encodes it.
    func jpeg(from pixelBuffer: CVPixelBuffer, size: CGSize) -> Data? {
        var image = CIImage(cvPixelBuffer: pixelBuffer)
        let extent = image.extent
        guard extent.width >= 1, extent.height >= 1, size.width >= 1, size.height >= 1 else { return nil }
        if abs(extent.width - size.width) > 0.5 || abs(extent.height - size.height) > 0.5 {
            image = image.transformed(by: CGAffineTransform(translationX: -extent.minX, y: -extent.minY)
                .concatenating(CGAffineTransform(scaleX: size.width / extent.width, y: size.height / extent.height)))
        }
        guard let cgImage = context.createCGImage(image, from: CGRect(origin: .zero, size: size), format: .RGBA8,
                                                  colorSpace: colorSpace, deferred: false) else { return nil }
        return jpeg(from: cgImage)
    }

    func jpeg(from image: CGImage) -> Data? {
        let data = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(data as CFMutableData, "public.jpeg" as CFString, 1, nil) else {
            return nil
        }
        let options = [kCGImageDestinationLossyCompressionQuality: Self.quality] as CFDictionary
        CGImageDestinationAddImage(destination, image, options)
        guard CGImageDestinationFinalize(destination) else { return nil }
        return data as Data
    }
}
