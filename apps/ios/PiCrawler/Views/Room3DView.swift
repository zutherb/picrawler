import SwiftUI

/// A simple 3D model of the explored room (map/room): floor tiles, short walls for obstacle cells
/// without a seen height, voxel columns from the camera's depth. Port of static/room3d.js.
/// Coordinates in cm: x right, y ahead, z up; origin = where exploring started.
struct RoomModel {
    struct Box { let x, y, z0, z1: Double; let voxel: Bool; let shade: Double }
    let cell: Double
    let floor: [CGPoint]           // lower-left corners
    let boxes: [Box]

    private static let wallCM = 20.0

    init?(_ room: JSON) {
        let grid = room["grid"].strings.map(Array.init)
        guard !grid.isEmpty, let cell = room["cell_cm"].double, cell > 0 else { return nil }
        self.cell = cell
        let n = Double(grid.count), voxel = room["voxel_cm"].double ?? 10
        var columns = [SIMD2<Int>: [Int]]()
        for v in room["voxels"].array {
            if let c = v[0].int, let r = v[1].int, let level = v[2].int { columns[SIMD2(c, r), default: []].append(level) }
        }
        let top = max(Self.wallCM, Double((columns.values.compactMap { $0.max() }.max() ?? -1) + 1) * voxel)
        var floor: [CGPoint] = [], boxes: [Box] = []
        for (r, row) in grid.enumerated() {
            for (c, ch) in row.enumerated() {
                let x = (Double(c) - n / 2) * cell, y = (n / 2 - Double(r) - 1) * cell
                if ch != "?" { floor.append(CGPoint(x: x, y: y)) }
                if let levels = columns[SIMD2(c, r)]?.sorted(), var start = levels.first {
                    for (i, level) in levels.enumerated() {         // one box per run of levels
                        let next = i + 1 < levels.count ? levels[i + 1] : nil
                        if let next, next <= level + 1 { continue }
                        let z1 = Double(level + 1) * voxel
                        boxes.append(Box(x: x, y: y, z0: Double(start) * voxel, z1: z1, voxel: true, shade: min(1, z1 / top)))
                        if let next { start = next }
                    }
                } else if ch == "#" {
                    boxes.append(Box(x: x, y: y, z0: 0, z1: Self.wallCM, voxel: false, shade: 0))
                }
            }
        }
        self.floor = floor
        self.boxes = boxes
    }

    /// Wavefront OBJ, metres, y up (x right, -z ahead) as most viewers expect.
    var obj: String {
        var vertices: [String] = [], faces = ["o floor"]
        func vertex(_ x: Double, _ y: Double, _ z: Double) -> Int {
            vertices.append(String(format: "v %.3f %.3f %.3f", locale: Locale(identifier: "en_US_POSIX"), x / 100, z / 100, -y / 100))
            return vertices.count
        }
        func face(_ ids: Int...) { faces.append("f " + ids.map(String.init).joined(separator: " ")) }
        let corners = [(0.0, 0.0), (cell, 0.0), (cell, cell), (0.0, cell)]
        for p in floor {
            let v = corners.map { vertex(p.x + $0.0, p.y + $0.1, 0) }
            face(v[0], v[1], v[2], v[3])
        }
        faces.append("o obstacles")
        for b in boxes {
            let lo = corners.map { vertex(b.x + $0.0, b.y + $0.1, b.z0) }
            let hi = corners.map { vertex(b.x + $0.0, b.y + $0.1, b.z1) }
            face(hi[0], hi[1], hi[2], hi[3])
            face(lo[3], lo[2], lo[1], lo[0])
            for i in 0..<4 { face(lo[i], lo[(i + 1) % 4], hi[(i + 1) % 4], hi[i]) }
        }
        return "# PiCrawler room model (map/room), metres, y up\n" + vertices.joined(separator: "\n") + "\n"
            + faces.joined(separator: "\n") + "\n"
    }
}

/// The room model, drawn back to front; drag turns and tilts it.
struct RoomCanvas: View {
    let model: RoomModel
    @State private var yaw = 0.5
    @State private var pitch = 0.9
    @State private var start: (yaw: Double, pitch: Double)?

    var body: some View {
        Canvas { context, size in draw(context, size) }
            .aspectRatio(1, contentMode: .fit)
            .background(Theme.deep2, in: RoundedRectangle(cornerRadius: 12))
            .overlay(RoundedRectangle(cornerRadius: 12).stroke(Theme.border))
            .contentShape(Rectangle())
            .gesture(DragGesture(minimumDistance: 4)
                .onChanged { drag in
                    let from = start ?? (yaw, pitch)
                    start = from
                    yaw = from.yaw + drag.translation.width * 0.01
                    pitch = max(0.25, min(1.5, from.pitch + drag.translation.height * 0.01))
                }
                .onEnded { _ in start = nil })
            .accessibilityLabel("3D model of the explored room")
    }

    private func draw(_ context: GraphicsContext, _ size: CGSize) {
        let s = model.cell
        let corners = model.floor + model.boxes.map { CGPoint(x: $0.x, y: $0.y) }
        guard let x0 = corners.map(\.x).min(), let x1 = corners.map(\.x).max(),
              let y0 = corners.map(\.y).min(), let y1 = corners.map(\.y).max() else { return }
        // centre on the room, sized so that it stays inside at any angle
        let mx = (x0 + x1 + s) / 2, my = (y0 + y1 + s) / 2
        let scale = size.width * 0.44 / max(50, hypot(x1 + s - x0, y1 + s - y0) / 2)
        let cy = cos(yaw), sy = sin(yaw), cp = cos(pitch), sp = sin(pitch)
        func depth(_ x: Double, _ y: Double) -> Double { (x - mx) * sy + (y - my) * cy }
        func project(_ x: Double, _ y: Double, _ z: Double) -> CGPoint {
            CGPoint(x: size.width / 2 + ((x - mx) * cy - (y - my) * sy) * scale,
                    y: size.height / 2 - (depth(x, y) * sp + z * cp) * scale)
        }
        func quad(_ points: [CGPoint], _ color: Color) {
            var path = Path()
            path.addLines(points)
            path.closeSubpath()
            context.fill(path, with: .color(color))
        }
        let square = [(0.0, 0.0), (s, 0.0), (s, s), (0.0, s)]
        for p in model.floor { quad(square.map { project(p.x + $0.0, p.y + $0.1, 0) }, Theme.muted.opacity(0.22)) }
        // outward normal and the face's two corners, only those facing the viewer
        let sides = [(n: (0.0, -1.0), a: 0, b: 1), (n: (1.0, 0.0), a: 1, b: 2), (n: (0.0, 1.0), a: 2, b: 3), (n: (-1.0, 0.0), a: 3, b: 0)]
            .filter { $0.n.0 * sy + $0.n.1 * cy < 0 }
        let order = model.boxes.map { (box: $0, depth: depth($0.x + s / 2, $0.y + s / 2)) }
            .sorted { $0.depth != $1.depth ? $0.depth > $1.depth : $0.box.z0 < $1.box.z0 }      // far first, low first
        for (b, _) in order {
            func color(_ light: Double) -> Color {
                let low = (122.0, 74.0, 10.0), high = (255.0, 197.0, 85.0)
                let rgb = b.voxel ? (low.0 + (high.0 - low.0) * b.shade, low.1 + (high.1 - low.1) * b.shade, low.2 + (high.2 - low.2) * b.shade)
                                  : (255.0, 138.0, 61.0)          // Theme.warn
                return Color(red: rgb.0 / 255 * light, green: rgb.1 / 255 * light, blue: rgb.2 / 255 * light)
            }
            for f in sides {
                let a = square[f.a], e = square[f.b]
                quad([project(b.x + a.0, b.y + a.1, b.z0), project(b.x + e.0, b.y + e.1, b.z0),
                      project(b.x + e.0, b.y + e.1, b.z1), project(b.x + a.0, b.y + a.1, b.z1)],
                     color(0.55 + 0.25 * abs(f.n.0 * cy - f.n.1 * sy)))
            }
            quad(square.map { project(b.x + $0.0, b.y + $0.1, b.z1) }, color(1))
        }
        // start point and "ahead"
        let origin = project(0, 0, 0)
        context.stroke(Path { $0.move(to: origin); $0.addLine(to: project(0, 40, 0)) }, with: .color(Theme.text), lineWidth: 2)
        context.fill(Path(ellipseIn: CGRect(x: origin.x - 4, y: origin.y - 4, width: 8, height: 8)), with: .color(Theme.text))
    }
}

/// The explored room (kept by the robot) as a map or in 3D, with its named rooms.
struct RoomPanel: View {
    @EnvironmentObject var model: AppModel
    @Environment(LiveData.self) private var live
    @State private var show3D = false
    @State private var share: ShareItem?

    var body: some View {
        if let map = live.roomMap, !map.grid.isEmpty {
            let room = RoomModel(live.room)
            Panel {
                PanelHeader("Room map") { Tag(status(map)) }
                Group {
                    if show3D, let room { RoomCanvas(model: room) } else { MapCanvas(map: map) }
                }
                .frame(maxWidth: 480).frame(maxWidth: .infinity)
                Note(info(map))
                HStack(spacing: 8) {
                    Button("3D") { show3D.toggle() }.buttonStyle(SmallButtonStyle(selected: show3D))
                        .accessibilityAddTraits(show3D ? .isSelected : [])
                    Button("Export .obj") { export(room) }.buttonStyle(SmallButtonStyle())
                }
                .disabled(room == nil)
            }
            .sheet(item: $share) { ShareSheet(item: $0) }
        }
    }

    private func status(_ map: LocalMap) -> String {
        var parts = ["\((live.room["free_m2"].double ?? 0).formatted()) m² free", Fmt.when(map.time)]
        if let name = live.room["name"].string, name != "home" { parts.append(name) }
        return parts.joined(separator: " · ")
    }

    private func info(_ map: LocalMap) -> String {
        let current = live.rooms["current"].string
        let names = live.rooms["rooms"].array.compactMap { $0["name"].string }.map { $0 == current ? "\($0) (here)" : $0 }
        return (names.isEmpty ? "" : "Rooms: \(names.joined(separator: ", ")). ")
            + (map.labels.isEmpty ? "" : "Seen: \(map.labels.joined(separator: ", ")). ")
            + "The centre is where exploring started, up is where the crawler faced when the map started."
    }

    private func export(_ room: RoomModel?) {
        guard let room else { return }
        let url = FileManager.default.temporaryDirectory.appending(path: "picrawler-room.obj")
        do {
            try room.obj.write(to: url, atomically: true, encoding: .utf8)
            share = ShareItem(url: url)
        } catch { model.message = "Export: \(error.localizedDescription)" }
    }
}
