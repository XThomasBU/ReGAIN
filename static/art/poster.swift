import AVFoundation
import AppKit

// usage: swift poster.swift <video> <out.jpg> [<video> <out.jpg> ...]
// Writes a 480px JPEG still per clip: the first of several sample points that isn't near-black.
func brightness(_ cg: CGImage) -> Double {
    let w = 16, h = 16
    var px = [UInt8](repeating: 0, count: w * h * 4)
    let ctx = CGContext(data: &px, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                        space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
    var s = 0.0
    for i in stride(from: 0, to: px.count, by: 4) { s += 0.299 * Double(px[i]) + 0.587 * Double(px[i + 1]) + 0.114 * Double(px[i + 2]) }
    return s / Double(w * h)
}

let a = Array(CommandLine.arguments.dropFirst())
for i in stride(from: 0, to: a.count - 1, by: 2) {
    let asset = AVURLAsset(url: URL(fileURLWithPath: a[i]))
    let gen = AVAssetImageGenerator(asset: asset)
    gen.appliesPreferredTrackTransform = true
    gen.maximumSize = CGSize(width: 480, height: 480)
    gen.requestedTimeToleranceBefore = .zero      // exact frames, not the nearest keyframe (often a black opening)
    gen.requestedTimeToleranceAfter = .zero
    let dur = CMTimeGetSeconds(asset.duration)
    var best: (CGImage, Double)? = nil
    for f in [0.35, 0.5, 0.65, 0.8, 0.2, 0.92] {
        let t = max(0.3, min(dur - 0.2, dur * f))
        guard let cg = try? gen.copyCGImage(at: CMTime(seconds: t, preferredTimescale: 600), actualTime: nil) else { continue }
        let b = brightness(cg)
        if best == nil || b > best!.1 { best = (cg, b) }
        if b > 25 { best = (cg, b); break }
    }
    if let cg = best?.0 {
        let rep = NSBitmapImageRep(cgImage: cg)
        try? rep.representation(using: .jpeg, properties: [.compressionFactor: 0.78])!.write(to: URL(fileURLWithPath: a[i + 1]))
    }
}
print("posters ok")
