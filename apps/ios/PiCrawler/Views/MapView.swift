import SwiftUI

/// A map around a point: the arbiter's look-around scan (map/local), the live map while the
/// crawler moves (map/world) or the explored room (map/room). Same grid, some extra fields each.
struct LocalMap {
    struct Sample { let headingDeg: Double; let cm: Double? }
    struct Object { let label: String; let headingDeg: Double; let cm: Double? }
    struct Ray { let headingDeg: Double; let cm: Double; let hit: Bool; let ultrasonic: Bool }

    let status: String               // scanning | done | aborted | refused | mapping | room
    let message: String?
    let done: Int
    let total: Int
    let samples: [Sample]
    let rays: [Ray]                  // demo replay only, drawn instead of the samples
    let objects: [Object]
    let trail: [CGPoint]             // path so far in cm, relative to the crawler, y ahead
    let hasFloor: Bool               // the camera's floor edge went into the grid
    let grid: [String]               // "?" unknown, "." free, "#" obstacle; row 0 = far ahead
    let radiusCM: Double
    let headingDeg: Double           // where the crawler faces on the map
    let nearest: (headingDeg: Double, cm: Double)?
    let clearestDeg: Double?
    let headingNote: String?
    let room: String?
    let time: Date

    init?(_ json: JSON) {
        guard let status = json["status"].string else { return nil }
        self.status = status
        message = json["message"].string
        done = json["progress"][0].int ?? 0
        total = json["progress"][1].int ?? 0
        samples = json["samples"].array.compactMap { s in
            s["heading_deg"].double.map { Sample(headingDeg: $0, cm: s["cm"].double) }
        }
        rays = json["rays"].array.compactMap { r in
            guard let heading = r["heading_deg"].double, let cm = r["cm"].double else { return nil }
            return Ray(headingDeg: heading, cm: cm, hit: r["hit"].bool ?? false, ultrasonic: r["source"].string == "ultrasonic")
        }
        objects = json["objects"].array.compactMap { o in
            guard let label = o["label"].string, let heading = o["heading_deg"].double else { return nil }
            return Object(label: label, headingDeg: heading, cm: o["cm"].double)
        }
        trail = json["trail"].array.compactMap { p in
            guard let x = p[0].double, let y = p[1].double else { return nil }
            return CGPoint(x: x, y: y)
        }
        hasFloor = !json["floor"].array.isEmpty
        grid = json["grid"].strings
        radiusCM = max(1, json["radius_cm"].double ?? 150)
        headingDeg = json["heading_deg"].double ?? 0
        if let heading = json["nearest"][0].double, let cm = json["nearest"][1].double { nearest = (heading, cm) }
        else { nearest = nil }
        clearestDeg = json["clearest_deg"].double
        switch json["heading_source"].string {
        case "imu": headingNote = "headings from the IMU (\(Fmt.number(json["turn_deg_measured"].double, 1))° per step)"
        case "mixed": headingNote = "headings partly from the IMU, partly guessed"
        default: headingNote = nil
        }
        room = json["room"].string
        time = json["ts"].date ?? Date()
    }

    var scanning: Bool { status == "scanning" }

    /// Every label once, in the order seen.
    var labels: [String] { objects.map(\.label).reduce(into: []) { if !$0.contains($1) { $0.append($1) } } }
}

/// Grid, measurement rays, range rings every 50 cm and the crawler in the
/// middle, like the web UI's Surroundings panel. Heading 0 is up, positive
/// headings turn left (counter-clockwise).
struct MapCanvas: View {
    let map: LocalMap?

    var body: some View {
        Canvas { context, size in
            let side = min(size.width, size.height)
            let center = CGPoint(x: size.width / 2, y: size.height / 2)
            let radius = map?.radiusCM ?? 150
            let scale = side / (2 * radius)
            let origin = CGPoint(x: center.x - side / 2, y: center.y - side / 2)

            if let grid = map?.grid, !grid.isEmpty {
                let cell = side / CGFloat(grid.count)
                var free = Path(), occupied = Path()       // one path each: overlapping edges stay invisible
                for (r, row) in grid.enumerated() {
                    for (c, ch) in row.enumerated() where ch != "?" {
                        let rect = CGRect(x: origin.x + CGFloat(c) * cell, y: origin.y + CGFloat(r) * cell,
                                          width: cell + 0.5, height: cell + 0.5)
                        if ch == "#" { occupied.addRect(rect) } else { free.addRect(rect) }
                    }
                }
                context.fill(free, with: .color(Theme.muted.opacity(0.22)))
                context.fill(occupied, with: .color(Theme.warn))
            }
            for cm in stride(from: 50.0, through: radius, by: 50) {
                let r = cm * scale
                context.stroke(Path(ellipseIn: CGRect(x: center.x - r, y: center.y - r, width: 2 * r, height: 2 * r)),
                               with: .color(.white.opacity(0.12)))
                context.draw(Text("\(Int(cm)) cm").font(.system(size: 10, design: .monospaced))
                                .foregroundColor(.white.opacity(0.45)),
                             at: CGPoint(x: center.x + 4, y: center.y - r + 8), anchor: .leading)
            }
            // demo replay: rays coloured by sensor, a dot where they hit
            for ray in map?.rays ?? [] {
                let color = ray.ultrasonic ? Theme.accent : Theme.text
                let end = point(ray.headingDeg, min(ray.cm, radius) * scale, from: center)
                context.stroke(line(center, end), with: .color(color.opacity(ray.hit ? 0.6 : 0.2)))
                if ray.hit { context.fill(dot(end, 2.5), with: .color(color)) }
            }
            for sample in map.map({ $0.rays.isEmpty ? $0.samples : [] }) ?? [] {
                let end = point(sample.headingDeg, min(sample.cm ?? radius, radius) * scale, from: center)
                context.stroke(line(center, end), with: .color(sample.cm == nil ? .white.opacity(0.15) : Theme.accent2.opacity(0.55)))
            }
            // objects the camera recognized; without a distance they sit at the edge
            for object in map?.objects ?? [] {
                let at = point(object.headingDeg, min(object.cm ?? radius * 0.92, radius * 0.92) * scale, from: center)
                let color: Color = object.cm == nil ? .white.opacity(0.55) : Theme.text
                context.fill(dot(at, 5), with: .color(color))
                let label = object.cm.map { "\(object.label) \(Int($0.rounded())) cm" } ?? object.label
                let text = context.resolve(Text(label).font(.system(size: 12, weight: .medium)).foregroundColor(color))
                let fits = at.x + 9 + text.measure(in: size).width <= size.width
                context.draw(text, at: CGPoint(x: at.x + (fits ? 9 : -9), y: at.y), anchor: fits ? .leading : .trailing)
            }
            if let trail = map?.trail, trail.count > 1 {
                var path = Path()
                path.addLines(trail.map { CGPoint(x: center.x + $0.x * scale, y: center.y - $0.y * scale) } + [center])
                context.stroke(path, with: .color(Theme.accent2.opacity(0.5)), style: StrokeStyle(lineWidth: 1, dash: [4, 4]))
            }
            var crawler = Path()
            crawler.addLines([CGPoint(x: 0, y: -11), CGPoint(x: -8, y: 8), CGPoint(x: 8, y: 8)])
            crawler.closeSubpath()
            let turn = CGAffineTransform(translationX: center.x, y: center.y).rotated(by: -(map?.headingDeg ?? 0) * .pi / 180)
            context.fill(crawler.applying(turn), with: .color(Theme.accent))
        }
        .aspectRatio(1, contentMode: .fit)
        .background(Theme.deep2, in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).stroke(Theme.border))
        .accessibilityLabel("Map around the crawler")
    }

    private func point(_ headingDeg: Double, _ distance: CGFloat, from center: CGPoint) -> CGPoint {
        let a = headingDeg * .pi / 180
        return CGPoint(x: center.x - sin(a) * distance, y: center.y - cos(a) * distance)
    }
    private func line(_ a: CGPoint, _ b: CGPoint) -> Path { Path { $0.move(to: a); $0.addLine(to: b) } }
    private func dot(_ p: CGPoint, _ r: CGFloat) -> Path {
        Path(ellipseIn: CGRect(x: p.x - r, y: p.y - r, width: 2 * r, height: 2 * r))
    }
}

/// The Surroundings panel: map, status, summary and the Scan button.
struct MapPanel: View {
    @EnvironmentObject var model: AppModel
    @Environment(LiveData.self) private var live

    var body: some View {
        Panel {
            PanelHeader("Surroundings") { Tag(statusText, color: warn ? Theme.warn : Theme.accent) }
            MapCanvas(map: live.localMap).frame(maxWidth: 480).frame(maxWidth: .infinity)
            Note(infoText)
            FlowLayout(spacing: 12) {
                legend(Color(hex: 0x3A3E4A), "free")
                legend(Theme.warn, "obstacle")
                legend(Theme.deep2, "unknown")
                legend(Theme.text, "object")
                Text("rings every 50 cm").font(.system(size: 11)).foregroundStyle(Theme.muted)
            }
            ScanButton()
        }
    }

    private var warn: Bool { ["aborted", "refused"].contains(live.localMap?.status ?? "") }

    private var statusText: String {
        guard let map = live.localMap else { return "no scan yet" }
        return map.scanning ? "scanning \(map.done)/\(map.total)" : map.status
    }

    private var infoText: String {
        guard let map = live.localMap else {
            return "The crawler turns once on the spot. After every step the ultrasonic sensor measures and the camera finds where the floor ends and what it sees."
        }
        if let message = map.message { return message }
        if map.scanning { return "Turning and measuring…" }
        var parts = [Fmt.time(map.time)]
        if let n = map.nearest { parts.append("nearest \(Fmt.number(n.cm)) cm at \(Fmt.number(n.headingDeg))°") }
        if let c = map.clearestDeg { parts.append("most room at \(Fmt.number(c))°") }
        if !map.labels.isEmpty { parts.append("seen: " + map.labels.joined(separator: ", ")) }
        if !map.hasFloor { parts.append("ultrasonic only (no camera floor data)") }
        if let note = map.headingNote { parts.append(note) }
        return parts.joined(separator: " · ") + ". Only valid where it was scanned."
    }

    private func legend(_ color: Color, _ text: String) -> some View {
        HStack(spacing: 5) {
            RoundedRectangle(cornerRadius: 2).fill(color).frame(width: 10, height: 10)
                .overlay(RoundedRectangle(cornerRadius: 2).stroke(Color.white.opacity(0.2)))
            Text(text).font(.system(size: 11)).foregroundStyle(Theme.muted)
        }
    }
}

/// Live map from the mapper, only there while it maps (needs the IMU).
struct WorldMapPanel: View {
    @Environment(LiveData.self) private var live

    var body: some View {
        if live.mapping {
            let m = live.world
            Panel {
                PanelHeader("Live map") { Tag(status(m)) }
                MapCanvas(map: live.worldMap).frame(maxWidth: 480).frame(maxWidth: .infinity)
                Note(info(m))
            }
        }
    }

    private func status(_ m: JSON) -> String {
        let minutes = m["since"].double.map { ((m["ts"].double ?? $0) - $0) / 60 } ?? 0
        var parts = ["\(Fmt.number((m["distance_cm"].double ?? 0) / 100, 1)) m walked", "\(Fmt.number(minutes)) min"]
        if m["exploring"].bool == true { parts.append("exploring") }
        if let room = m["room"].string { parts.append(room) }
        return parts.joined(separator: " · ")
    }

    private func info(_ m: JSON) -> String {
        let c = m["corrections"]
        func n(_ key: String) -> Int { c[key].int ?? 0 }
        let fixes = n("ultrasonic") + n("flow") + n("scan") + n("loop"), held = n("stuck") + n("bump")
        return "Step \(Fmt.number(m["step_cm"].double, 1)) cm (learned) · \(fixes) position fixes (wall \(n("ultrasonic")), "
            + "floor \(n("flow")), scan \(n("scan")), known place \(n("loop")))"
            + (held > 0 ? " · \(held)× held back or bumped" : "")
            + " · IMU drift \(Fmt.number(m["yaw_bias_deg_s"].double, 3))°/s. Up is where it faced when the map started; the dashed line is its path."
    }
}

/// The look-around scan: the crawler turns once on the spot. Admins only.
struct ScanButton: View {
    @EnvironmentObject var model: AppModel
    @Environment(LiveData.self) private var live

    var body: some View {
        Button("Scan") { Task { await model.run("Scan") { try await $0.post("api/map/scan") } } }
            .buttonStyle(OutlineButtonStyle())
            .disabled(live.localMap?.scanning == true)
    }
}
