import SwiftUI

/// Camera, agent and status next to map, depth, recent log and the display mirror.
struct LiveView: View {
    @EnvironmentObject var model: AppModel
    let showLog: () -> Void

    var body: some View {
        PageColumns {
            CameraPanel()
            if model.isAdmin { AgentPanel() }
            StatusPanel()
        } side: {
            SideMapPanel()
            DepthPanel()
            RecentPanel(showLog: showLog)
            OledPanel()
        }
    }
}

struct CameraPanel: View {
    @EnvironmentObject var model: AppModel
    @Environment(LiveData.self) private var live
    @AppStorage("showBoxes") private var boxes = true
    @AppStorage("showPose") private var poses = true
    @State private var recordingBusy = false

    var body: some View {
        Panel {
            PanelHeader("Camera") {
                if live.recording.active {
                    Text("● REC \(Fmt.duration(live.recording.elapsed))")
                        .font(.system(size: 12, weight: .bold, design: .monospaced)).foregroundStyle(Theme.bad)
                }
            }
            VideoView(boxes: boxes, poses: poses)
            FlowLayout(spacing: 8) {
                Button("Boxes") { boxes.toggle() }.buttonStyle(SmallButtonStyle(selected: boxes))
                    .accessibilityAddTraits(boxes ? .isSelected : [])
                Button("Pose") { poses.toggle() }.buttonStyle(SmallButtonStyle(selected: poses))
                    .accessibilityAddTraits(poses ? .isSelected : [])
                BlurButton()
                if model.isAdmin { RecordButton(busy: $recordingBusy) }
            }
            if !live.detections.isEmpty, Date().timeIntervalSince(live.detectionsAt) < 2 {
                Text(live.detections.map(\.label).joined(separator: ", "))
                    .font(.system(size: 12, design: .monospaced)).foregroundStyle(Theme.muted).lineLimit(1)
            }
        }
    }
}

/// Face blurring happens on the robot, before the picture leaves it. Everyone may switch it on, only admins off.
struct BlurButton: View {
    @EnvironmentObject var model: AppModel
    @Environment(LiveData.self) private var live
    @State private var busy = false

    var body: some View {
        let vision = live.status["vision"]
        let on = vision.online && vision["blur_faces"].bool != false
        Button { Task { await toggle(!on) } } label: {
            Label(on ? "Faces blurred" : vision.online ? "Faces visible" : "Blur: offline",
                  systemImage: on ? "eye.slash" : "eye")
        }
        .buttonStyle(SmallButtonStyle(kind: !on && vision.online ? .danger : .normal, selected: on))
        .disabled(busy || !vision.online || (on && !model.isAdmin))
        .accessibilityHint("Switches face blurring on the robot")
    }

    private func toggle(_ blur: Bool) async {
        busy = true
        await model.run("Face blurring") { try await $0.post("api/vision/privacy", ["blur_faces": blur]) }
        busy = false
    }
}

struct RecordButton: View {
    @EnvironmentObject var model: AppModel
    @Environment(LiveData.self) private var live
    @Binding var busy: Bool

    var body: some View {
        let active = live.recording.active
        Button(active ? "■ Stop recording" : "● Record") {
            Task { busy = true; await model.toggleRecording(); busy = false }
        }
        .buttonStyle(SmallButtonStyle(kind: .danger, selected: false))
        .disabled(busy)
        .onChange(of: active) {
            let last = live.recording.last
            guard !active, last.exists else { return }
            let text = "Recording saved (\(Fmt.duration(last["duration_s"].double)), \(last["reason"].string ?? "")). See Videos."
            if last["reason"].string == "error" { model.message = text } else { model.notice = text }
        }
    }
}

/// Ask the agent in words; speech language of agent, recognizer and voice.
struct AgentPanel: View {
    @EnvironmentObject var model: AppModel
    @Environment(LiveData.self) private var live
    @State private var text = ""
    @State private var busy = false

    var body: some View {
        let agent = live.status["agent"]
        Panel {
            PanelHeader("Agent") {
                Text(state(agent)).font(.system(size: 11, design: .monospaced)).foregroundStyle(Theme.muted).lineLimit(1)
            }
            HStack(spacing: 8) {
                TextField("e.g. find the cat / walk two steps forward", text: $text)
                    .textFieldStyle(FieldStyle())
                    .submitLabel(.send)
                    .onSubmit(send)
                Button("Send", action: send).buttonStyle(SmallButtonStyle(kind: .primary))
                    .disabled(busy || text.trimmingCharacters(in: .whitespaces).isEmpty)
            }
            let choices = agent["languages"].strings
            if agent.online, choices.count > 1 {
                HStack(spacing: 8) {
                    Text("Language").font(.system(size: 13)).foregroundStyle(Theme.muted)
                    ForEach(choices, id: \.self) { code in
                        Button(["de": "Deutsch", "en": "English"][code] ?? code) { Task { await setLanguage(code) } }
                            .buttonStyle(SmallButtonStyle(selected: agent["language"].string == code))
                            .disabled(busy)
                    }
                }
            }
            ForEach(live.replies) { reply in
                VStack(alignment: .leading, spacing: 2) {
                    Text("\(Fmt.time(reply.time)) · \(reply.request)").font(.system(size: 12)).foregroundStyle(Theme.muted)
                    Text(reply.text).font(.system(size: 14, weight: .semibold)).foregroundStyle(Theme.text)
                    Text(reply.meta).font(.system(size: 11, design: .monospaced)).foregroundStyle(Theme.muted)
                }
            }
        }
    }

    private func state(_ agent: JSON) -> String {
        guard agent.online else { return "agent offline" }
        return (agent["busy"].bool == true ? "thinking…" : "ready") + " · " + agent["brains"].strings.joined(separator: " → ")
    }

    private func send() {
        let request = String(text.trimmingCharacters(in: .whitespacesAndNewlines).prefix(500))
        guard !request.isEmpty, !busy else { return }
        Task {
            busy = true
            if await model.run("Agent", { try await $0.post("api/agent/ask", ["text": request]) }) { text = "" }
            busy = false
        }
    }

    private func setLanguage(_ code: String) async {
        busy = true
        await model.run("Language") { try await $0.post("api/language", ["language": code]) }
        busy = false
    }
}

struct StatusPanel: View {
    @EnvironmentObject var model: AppModel
    @Environment(LiveData.self) private var live

    var body: some View {
        Panel {
            PanelHeader("Status")
            TileGrid(tiles: tiles(live.status))
            Button("Stop and sit down") { model.stop(sit: true) }.buttonStyle(OutlineButtonStyle())
        }
    }

    private func tiles(_ s: JSON) -> [Tile] {
        func service(_ label: String, _ json: JSON) -> Tile {
            Tile(label: label, value: json.online ? "online" : "offline", level: json.online ? .ok : .bad)
        }
        var out = [service("Body", s["body"])]
        if let b = live.battery {
            let level = b["level"].string
            out.append(Tile(label: "Battery", value: "\(b["percent"].int ?? 0) % · \(Fmt.number(b["voltage"].double, 2)) V",
                            level: level == "critical" ? .bad : level == "low" ? .warn : .ok))
            if let left = Self.runtime(b["minutes_left"]) { out.append(Tile(label: "Runtime", value: left, level: .ok)) }
        }
        let motion = s["motion"]["status"].string
        out.append(Tile(label: "Motion", value: live.motion, level: motion == "error" ? .bad : motion == "running" ? .warn : .ok,
                        detail: motion == "error" ? s["motion"]["error"].string : nil))
        out.append(service("Arbiter", s["arbiter"]))
        let v = s["vision"], tpu = v["tpu"].bool == true
        out.append(Tile(label: "Vision", value: v.online ? "\(v["mode"].string ?? "?")\(tpu ? "" : ", no accelerator") · \(Fmt.number(v["fps"].double)) fps" : "offline",
                        level: !v.online ? .bad : v["error"].exists || !tpu ? .warn : .ok, detail: v["error"].string))
        if v.online, let ms = v["inference_ms"].double { out.append(Tile(label: "Inference", value: "\(Fmt.number(ms, 1)) ms", level: .ok)) }
        let cm = live.distanceCM
        out.append(Tile(label: "Distance", value: cm.map { "\(Fmt.number($0)) cm" } ?? "–", level: cm.map { $0 < 15 ? .bad : .ok } ?? .neutral))
        let pad = s["sensors"]["gamepad"], connected = pad["connected"].bool == true
        out.append(Tile(label: "Gamepad", value: connected ? pad["name"].string ?? "connected" : "not connected", level: connected ? .ok : .neutral))
        let speech = s["sensors"]["speech"]
        if speech.exists {
            let failed = speech["error"].exists, off = speech["listening"].bool == false
            out.append(Tile(label: "Microphone", value: !speech.online ? "offline" : failed ? "ASR error" : off ? "released" : "listening",
                            level: !speech.online ? .bad : failed ? .warn : off ? .neutral : .ok))
        }
        let agent = s["agent"]
        if agent.exists {
            let thinking = agent["busy"].bool == true
            out.append(Tile(label: "Agent", value: !agent.online ? "offline" : thinking ? "thinking…" : "ready",
                            level: !agent.online ? .bad : thinking ? .warn : .ok))
        }
        return out
    }

    /// Learned runtime (state/battery minutes_left): "≈ 35 min walking · 2.5 h standing".
    static func runtime(_ left: JSON) -> String? {
        func text(_ minutes: Double) -> String {
            minutes >= 90 ? "\(Fmt.number(minutes / 60, 1)) h" : "\(Fmt.number(minutes)) min"
        }
        let parts = [left["walking"].double.map { "≈ \(text($0)) walking" }, left["standing"].double.map { "\(text($0)) standing" }]
            .compactMap { $0 }
        return parts.isEmpty ? nil : parts.joined(separator: " · ")
    }
}

/// The live map while the mapper maps, else the last scan. A running scan and, for 30 s, its result come first.
struct SideMapPanel: View {
    @EnvironmentObject var model: AppModel
    @Environment(LiveData.self) private var live
    @State private var scanEnded: Date?

    var body: some View {
        Panel {
            PanelHeader("Map") { Tag(source, color: !showsLive && failed ? Theme.warn : Theme.accent) }
            MapCanvas(map: showsLive ? live.worldMap : live.localMap).frame(maxWidth: 480).frame(maxWidth: .infinity)
            if model.isAdmin { ScanButton() }
        }
        .onChange(of: scanning) { if !scanning { scanEnded = Date() } }
        .task(id: scanEnded) {
            guard scanEnded != nil, (try? await Task.sleep(for: .seconds(30))) != nil else { return }
            scanEnded = nil
        }
    }

    private var scanning: Bool { live.localMap?.scanning == true }
    private var failed: Bool { ["aborted", "refused"].contains(live.localMap?.status ?? "") }
    private var showsLive: Bool { live.mapping && !scanning && scanEnded == nil }

    private var source: String {
        if showsLive { return "live" + (live.worldMap?.room.map { " · \($0)" } ?? "") }
        guard let scan = live.localMap else { return "no map yet" }
        return scan.scanning ? "scanning \(scan.done)/\(scan.total)" : failed ? "scan \(scan.status)" : "last scan"
    }
}

struct RecentPanel: View {
    @Environment(LiveData.self) private var live
    let showLog: () -> Void

    var body: some View {
        Panel {
            HStack {
                Theme.eyebrow("Recent")
                Spacer()
                Button("Show all", action: showLog).buttonStyle(SmallButtonStyle())
            }
            if live.recent.isEmpty { Note("Nothing seen or logged yet.") }
            ForEach(live.recent.prefix(6)) { LogRowView(row: $0) }
        }
    }
}

/// Mirror of the robot's OLED, once the display service sends a picture.
struct OledPanel: View {
    @Environment(LiveData.self) private var live
    @EnvironmentObject var model: AppModel

    var body: some View {
        Group {
            if let frame = live.oled {
                Panel {
                    PanelHeader("Display") {
                        Text(frame.time.map { "mirror, \(Fmt.time($0))" } ?? "mirror")
                            .font(.system(size: 11, design: .monospaced)).foregroundStyle(Theme.muted)
                    }
                    Canvas(opaque: true) { context, size in
                        let cell = CGSize(width: size.width / CGFloat(frame.width), height: size.height / CGFloat(frame.height))
                        context.fill(Path(CGRect(origin: .zero, size: size)), with: .color(Color(hex: 0x060812)))
                        var lit = Path()
                        for y in 0..<frame.height {
                            for x in 0..<frame.width where frame.lit(x, y) {
                                lit.addRect(CGRect(x: CGFloat(x) * cell.width, y: CGFloat(y) * cell.height, width: cell.width, height: cell.height))
                            }
                        }
                        context.fill(lit, with: .color(Color(hex: 0xE8F6FF)))
                    }
                    .aspectRatio(CGFloat(frame.width) / CGFloat(frame.height), contentMode: .fit)
                    .clipShape(RoundedRectangle(cornerRadius: 6))
                    .accessibilityLabel("The robot's display")
                }
            }
        }
        .task {
            // the last picture; new ones arrive as events
            if live.oled == nil, let frame = try? await model.client?.get("api/display") { live.apply("display", frame) }
        }
    }
}
