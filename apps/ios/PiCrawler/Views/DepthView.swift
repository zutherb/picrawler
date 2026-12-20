import SwiftUI

/// Distances from the camera image; shown while they arrive, gone five seconds after they stop.
struct DepthPanel: View {
    @Environment(LiveData.self) private var live
    var explain = false

    var body: some View {
        TimelineView(.periodic(from: .now, by: 1)) { _ in
            if let depth = live.depth, Date().timeIntervalSince(live.depthAt) < 5 {
                Panel {
                    PanelHeader("Depth (camera)") { Tag(depth.caption) }
                    DepthCanvas(depth: depth)
                    if explain {
                        Note("Distances in cm estimated from the camera image, like a ToF sensor: brighter = nearer, red outline = something standing closer than the floor would be, red hatching = the floor ends there (a step down).")
                    }
                }
            }
        }
    }
}

struct DepthCanvas: View {
    let depth: DepthGrid

    var body: some View {
        Canvas { context, size in
            guard depth.ok, let first = depth.cm.first, !first.isEmpty else { return }
            let cell = CGSize(width: size.width / CGFloat(first.count), height: size.height / CGFloat(depth.cm.count))
            for (r, row) in depth.cm.enumerated() {
                for (c, cm) in row.enumerated() {
                    let rect = CGRect(x: CGFloat(c) * cell.width, y: CGFloat(r) * cell.height, width: cell.width, height: cell.height)
                    if let cm {
                        let near = max(0, min(1, 1 - cm / depth.maxCM))
                        context.fill(Path(rect.insetBy(dx: 1, dy: 1)), with: .color(Theme.accent.opacity(0.08 + 0.85 * near)))
                        context.draw(Text(Fmt.number(cm)).font(.system(size: min(12, cell.height * 0.45), design: .monospaced))
                                        .foregroundColor(near > 0.55 ? Theme.deep : Color(hex: 0xC9CCD6)),
                                     at: CGPoint(x: rect.midX, y: rect.midY))
                    }
                    if flag(depth.obstacle, r, c) {
                        context.stroke(Path(rect.insetBy(dx: 2, dy: 2)), with: .color(Theme.bad), lineWidth: 2)
                    }
                    if flag(depth.drop, r, c) {
                        var hatch = Path()
                        for k in stride(from: -cell.height, to: cell.width, by: 8) {
                            hatch.move(to: CGPoint(x: rect.minX + k, y: rect.maxY))
                            hatch.addLine(to: CGPoint(x: rect.minX + k + cell.height, y: rect.minY))
                        }
                        var clipped = context
                        clipped.clip(to: Path(rect.insetBy(dx: 2, dy: 2)))
                        clipped.stroke(hatch, with: .color(Theme.bad), lineWidth: 1.5)
                    }
                }
            }
        }
        .aspectRatio(16 / 9, contentMode: .fit)
        .background(Theme.deep2)
        .clipShape(RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).stroke(Theme.border))
        .accessibilityLabel("Distance grid from the camera")
    }

    private func flag(_ grid: [[Bool]], _ r: Int, _ c: Int) -> Bool {
        grid.indices.contains(r) && grid[r].indices.contains(c) && grid[r][c]
    }
}
