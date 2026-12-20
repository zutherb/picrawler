import SwiftUI

/// The newest JPEG of the MJPEG stream with detection boxes and the body pose on top.
struct VideoView: View {
    @Environment(LiveData.self) private var live
    var boxes = true
    var poses = true

    private static let boxTTL = 0.6, gestureTTL = 2.0

    var body: some View {
        ZStack {
            Theme.deep2
            if let jpeg = live.frame, let image = UIImage(data: jpeg) {
                Image(uiImage: image).resizable().aspectRatio(contentMode: .fit)
                    .overlay {
                        // the timeline lets old boxes disappear when nothing new arrives
                        TimelineView(.periodic(from: .now, by: 0.3)) { _ in overlay }
                    }
                    .accessibilityLabel("Camera stream")
            } else {
                GridBackground()
                Text(live.videoError ?? "Connecting to the camera…")
                    .font(.system(size: 13, design: .monospaced)).foregroundStyle(Theme.muted)
                    .multilineTextAlignment(.center).padding()
            }
        }
        .aspectRatio(16 / 9, contentMode: .fit)
        .clipShape(RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).stroke(Theme.border))
    }

    private var overlay: some View {
        func fresh(_ date: Date, _ ttl: Double) -> Bool { Date().timeIntervalSince(date) < ttl }
        return SceneOverlay(objects: boxes && fresh(live.detectionsAt, Self.boxTTL) ? live.detections : [],
                            pose: poses && fresh(live.poseAt, Self.boxTTL) ? live.pose : nil,
                            gesture: poses && fresh(live.gestureAt, Self.gestureTTL) ? live.gesture : "")
    }
}

/// Boxes, body and gesture caption over a picture, as static/app.js draws them (live and in videos).
struct SceneOverlay: View {
    let objects: [Detection]
    let pose: Pose?
    let gesture: String

    static let boxColors: [UInt32] = [0xFFB020, 0xFFC555, 0xFF8A3D, 0xFF5F57, 0xB3B6C2]

    /// The same label has the same colour as in the browser.
    static func colorIndex(_ label: String) -> Int {
        Int(label.unicodeScalars.reduce(UInt32(0)) { $0 &* 31 &+ UInt32(String($1).utf16.first ?? 0) } % UInt32(boxColors.count))
    }

    private static let minScore = 0.3                  // as in services/arbiter/gestures.py
    private static let limbs: [(color: UInt32, lines: [(Int, Int)], hand: Int?, letter: String)] = [
        (0xB3B6C2, [(5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)], nil, ""),
        (0xF4F1EA, [(5, 7), (7, 9)], 9, "L"),
        (0xFFB020, [(6, 8), (8, 10)], 10, "R"),
    ]

    var body: some View {
        Canvas { context, size in
            drawBoxes(context, size)
            if let pose, pose.points.count == 17 { drawPose(context, size, pose.points) }
            if !gesture.isEmpty { drawGesture(context, size) }
        }
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }

    private func drawBoxes(_ context: GraphicsContext, _ size: CGSize) {
        var placed: [CGRect] = []                      // labels, stacked so they never overlap
        for object in objects {
            let b = object.box
            let color = Color(hex: Self.boxColors[Self.colorIndex(object.label)])
            let rect = CGRect(x: b[0] * size.width, y: b[1] * size.height,
                              width: (b[2] - b[0]) * size.width, height: (b[3] - b[1]) * size.height)
            context.stroke(Path(rect), with: .color(color), lineWidth: 2)
            let text = context.resolve(Text(object.caption).font(.system(size: 12)).foregroundColor(.black))
            var label = CGRect(x: rect.minX, y: max(0, rect.minY - 18), width: text.measure(in: size).width + 8, height: 18)
            while placed.contains(where: { $0.insetBy(dx: -2, dy: -1).intersects(label) }) { label.origin.y += 20 }
            placed.append(label)
            context.fill(Path(label), with: .color(color))
            context.draw(text, at: CGPoint(x: label.minX + 4, y: label.midY), anchor: .leading)
        }
    }

    private func drawPose(_ context: GraphicsContext, _ size: CGSize, _ points: [Pose.Point]) {
        func at(_ i: Int) -> CGPoint? {
            points[i].score >= Self.minScore ? CGPoint(x: points[i].x * size.width, y: points[i].y * size.height) : nil
        }
        for limb in Self.limbs {
            var path = Path()
            for (a, b) in limb.lines { if let a = at(a), let b = at(b) { path.move(to: a); path.addLine(to: b) } }
            let arm = limb.hand != nil
            // dark edge: readable on a bright wall too
            context.stroke(path, with: .color(Theme.deep), style: StrokeStyle(lineWidth: arm ? 7 : 5, lineCap: .round))
            context.stroke(path, with: .color(Color(hex: limb.color)), style: StrokeStyle(lineWidth: arm ? 4 : 2, lineCap: .round))
            guard let hand = limb.hand.flatMap(at) else { continue }
            context.fill(Path(ellipseIn: CGRect(x: hand.x - 9, y: hand.y - 9, width: 18, height: 18)), with: .color(Color(hex: limb.color)))
            context.draw(Text(limb.letter).font(.system(size: 12, weight: .bold)).foregroundColor(Color(hex: 0x101018)), at: hand)
        }
    }

    private func drawGesture(_ context: GraphicsContext, _ size: CGSize) {
        let text = context.resolve(Text(gesture).font(.system(size: 17, weight: .bold)).foregroundColor(Color(hex: 0x101018)))
        let width = text.measure(in: size).width + 24
        let center = CGPoint(x: size.width / 2, y: size.height * 0.78)    // not at the top: the raised hand is there
        context.fill(Path(CGRect(x: center.x - width / 2, y: center.y - 16, width: width, height: 32)), with: .color(Theme.accent))
        context.draw(text, at: center)
    }
}

struct GridBackground: View {
    var body: some View {
        Canvas { context, size in
            var path = Path()
            stride(from: 0, through: size.width, by: 36).forEach { x in
                path.move(to: CGPoint(x: x, y: 0)); path.addLine(to: CGPoint(x: x, y: size.height))
            }
            stride(from: 0, through: size.height, by: 36).forEach { y in
                path.move(to: CGPoint(x: 0, y: y)); path.addLine(to: CGPoint(x: size.width, y: y))
            }
            context.stroke(path, with: .color(.white.opacity(0.05)), lineWidth: 1)
        }
    }
}
