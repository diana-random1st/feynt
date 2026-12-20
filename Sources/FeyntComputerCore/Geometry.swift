import CoreGraphics
import Foundation

/// The coordinate space the model works in.
///
/// Freefall shows the model one display at a time, scaled to a fixed-width "canvas"
/// (e.g. 1280 px wide). Screenshots are rendered at exactly the canvas size, and every
/// coordinate in the element list is expressed in canvas pixels, so the model only ever
/// deals with one coordinate system.
///
/// Screen coordinates throughout Freefall are **Quartz global display coordinates**:
/// origin at the top-left of the primary display, y grows downward, units are points.
/// This is the space used by `CGEvent` and the Accessibility API.
public struct Canvas: Sendable, Equatable {
    /// The display's frame in Quartz global points.
    public var displayFrame: CGRect
    /// The canvas size in pixels (what the model sees).
    public var size: CGSize

    public init(displayFrame: CGRect, size: CGSize) {
        self.displayFrame = displayFrame
        self.size = size
    }

    /// A canvas `maxWidth` pixels wide (never upscaled) with the display's aspect ratio.
    public static func fitting(display: CGRect, maxWidth: Int) -> Canvas {
        let width = max(1, min(CGFloat(maxWidth), display.width.rounded()))
        let scale = display.width > 0 ? width / display.width : 1
        let height = max(1, (display.height * scale).rounded())
        return Canvas(displayFrame: display, size: CGSize(width: width, height: height))
    }

    /// Canvas pixels per screen point.
    public var scale: CGFloat {
        displayFrame.width > 0 ? size.width / displayFrame.width : 1
    }

    public func toCanvas(_ p: CGPoint) -> CGPoint {
        CGPoint(x: (p.x - displayFrame.minX) * scale, y: (p.y - displayFrame.minY) * scale)
    }

    public func toScreen(_ p: CGPoint) -> CGPoint {
        let s = scale
        return CGPoint(x: displayFrame.minX + p.x / s, y: displayFrame.minY + p.y / s)
    }

    public func toCanvas(_ r: CGRect) -> CGRect {
        let o = toCanvas(r.origin)
        return CGRect(x: o.x, y: o.y, width: r.width * scale, height: r.height * scale)
    }

    public func toScreen(_ r: CGRect) -> CGRect {
        let o = toScreen(r.origin)
        let s = scale
        return CGRect(x: o.x, y: o.y, width: r.width / s, height: r.height / s)
    }

    /// True if a canvas point lies inside the canvas (inclusive edges, small tolerance).
    public func contains(canvasPoint p: CGPoint) -> Bool {
        p.x >= -1 && p.y >= -1 && p.x <= size.width + 1 && p.y <= size.height + 1
    }

    /// A placeholder used before the first observation.
    public static let unknown = Canvas(displayFrame: CGRect(x: 0, y: 0, width: 1440, height: 900),
                                       size: CGSize(width: 1280, height: 800))
}

public extension CGRect {
    var center: CGPoint { CGPoint(x: midX, y: midY) }
}
