import SwiftUI

/// Services with their logs, vision mode, Bluetooth and the gamepad test.
struct AdminView: View {
    var body: some View {
        ScrollView {
            VStack(spacing: 14) {
                ServicesPanel()
                VisionModePanel()
                BluetoothPanel()
                GamepadPanel()
            }
            .padding(14)
            .frame(maxWidth: 1000).frame(maxWidth: .infinity)
        }
    }
}

struct ServicesPanel: View {
    /// Something that needs a second tap.
    private enum Question: Identifiable {
        case unit(String, String), power(String)
        var id: String { text }
        var text: String {
            switch self {
            case .unit(let unit, let action): return "\(action.capitalized) \(unit)?"
            case .power(let action): return action == "poweroff" ? "Shut down the robot?" : "Reboot the robot?"
            }
        }
        var button: String {
            switch self {
            case .unit(_, let action): return action.capitalized
            case .power(let action): return action == "poweroff" ? "Shut down" : "Reboot"
            }
        }
    }

    @EnvironmentObject var model: AppModel
    @State private var services: [JSON] = []
    @State private var question: Question?
    @State private var journal: String?           // unit whose log is open
    @State private var busy = false

    var body: some View {
        Panel {
            PanelHeader("Services") {
                Spacer()
                Button("Reboot") { question = .power("reboot") }.buttonStyle(SmallButtonStyle(kind: .danger))
                Button("Shut down") { question = .power("poweroff") }.buttonStyle(SmallButtonStyle(kind: .danger))
            }
            Note("Reboot and shut down let the crawler sit down first. The hardware check is on the System page.")
            ForEach(services.indices, id: \.self) { i in
                let unit = services[i]["unit"].string ?? "?"
                row(services[i], unit)
                if journal == unit { JournalView(unit: unit, close: { journal = nil }).id(unit) }
            }
        }
        .disabled(busy)
        .task {
            while !Task.isCancelled {
                await load()
                try? await Task.sleep(for: .seconds(10))
            }
        }
        .confirmationDialog(question?.text ?? "", isPresented: Binding(shows: $question), titleVisibility: .visible, presenting: question) { q in
            Button(q.button, role: .destructive) { question = nil; Task { await perform(q) } }
            Button("Cancel", role: .cancel) { question = nil }
        }
    }

    private func row(_ s: JSON, _ unit: String) -> some View {
        let active = s["active"].string ?? "?"
        let running = active == "active" || active == "activating"
        return VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 7) {
                Circle().fill(active == "active" ? Theme.ok : active == "failed" ? Theme.bad : Theme.warn).frame(width: 8, height: 8)
                Text(unit).font(.system(size: 14, weight: .semibold)).foregroundStyle(Theme.text).lineLimit(1).truncationMode(.middle)
            }
            Text(["\(active) (\(s["sub"].string ?? "?"))", Fmt.size(s["memory"].double), s["since"].string ?? ""].filter { !$0.isEmpty }.joined(separator: " · "))
                .font(.system(size: 11, design: .monospaced)).foregroundStyle(Theme.muted)
            HStack(spacing: 8) {
                Button("Log") { journal = journal == unit ? nil : unit }.buttonStyle(SmallButtonStyle(selected: journal == unit))
                Button("Restart") { question = .unit(unit, "restart") }.buttonStyle(SmallButtonStyle())
                if !running {
                    Button("Start") { Task { await perform(.unit(unit, "start")) } }.buttonStyle(SmallButtonStyle(kind: .primary))
                } else if unit != "picrawler-web.service" {          // stopping it would cut off this app
                    Button("Stop") { question = .unit(unit, "stop") }.buttonStyle(SmallButtonStyle(kind: .danger))
                }
            }
        }
        .padding(.vertical, 4)
    }

    private func load() async {
        if let data = try? await model.client?.get("api/system") { services = data["services"].array }
    }

    private func perform(_ q: Question) async {
        busy = true
        defer { busy = false }
        switch q {
        case .unit(let unit, let action):
            if await model.run("\(action) failed", { try await $0.post("api/system/unit", ["unit": unit, "action": action], timeout: 60) }) {
                model.notice = "\(unit): \(action) done"
                await load()
            }
        case .power(let action):
            model.notice = "Sitting down, then " + (action == "poweroff" ? "shutting down…" : "rebooting…")
            await model.run("\(action) failed") { try await $0.post("api/system/power", ["action": action], timeout: 60) }
        }
    }
}

/// journalctl of one unit: the last 100 lines, or following.
struct JournalView: View {
    private struct Line: Identifiable { let id: Int; let text: String }

    @EnvironmentObject var model: AppModel
    let unit: String
    let close: () -> Void
    @State private var lines: [Line] = []
    @State private var next = 0
    @State private var follow = false

    private static let maxLines = 1000

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Text("journalctl -u \(unit)" + (follow ? " -f" : " -n 100")).font(.system(size: 11, design: .monospaced)).foregroundStyle(Theme.muted)
                    .lineLimit(1).truncationMode(.middle)
                Spacer()
                Button(follow ? "Stop following" : "Follow") { follow.toggle() }.buttonStyle(SmallButtonStyle(selected: follow))
                Button("Close", action: close).buttonStyle(SmallButtonStyle())
            }
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 2) {
                    ForEach(lines) { line in
                        Text(line.text).font(.system(size: 11, design: .monospaced)).foregroundStyle(Theme.text)
                            .frame(maxWidth: .infinity, alignment: .leading).textSelection(.enabled)
                    }
                }
            }
            .defaultScrollAnchor(.bottom)
            .frame(height: 260)
        }
        .padding(12)
        .background(Theme.deep2, in: RoundedRectangle(cornerRadius: 10))
        .task(id: follow) { await load() }
    }

    private func load() async {
        lines = []
        guard let client = model.client else { return }
        if follow {
            do {
                for try await line in client.textEvents("api/system/journal/follow", query: ["unit": unit]) { add([line]) }
            } catch is CancellationError { return } catch {
                if !Task.isCancelled { model.message = "Live log: \(error.localizedDescription)" }
            }
            if !Task.isCancelled { follow = false }
        } else {
            await model.run("Log") { add(try await $0.text("api/system/journal", ["unit": unit]).split(separator: "\n").map(String.init)) }
        }
    }

    private func add(_ new: [String]) {
        for text in new { lines.append(Line(id: next, text: text)); next += 1 }
        if lines.count > Self.maxLines { lines.removeFirst(lines.count - Self.maxLines) }
    }
}

struct VisionModePanel: View {
    @EnvironmentObject var model: AppModel
    @Environment(LiveData.self) private var live

    private static let modes = [("detect", "Objects and gestures"), ("pose", "Gestures only (pose)"), ("imprint", "Learn objects (imprint)"), ("off", "Off (stream only)")]

    var body: some View {
        let v = live.status["vision"]
        Panel {
            PanelHeader("Vision mode") {
                Text(!v.online ? "vision service offline" : v["error"].string ?? (v["tpu"].bool == true ? "\(v["accelerator"].string ?? "TPU") ready" : "no accelerator"))
                    .font(.system(size: 11, design: .monospaced)).foregroundStyle(Theme.muted)
            }
            FlowLayout(spacing: 8) {
                ForEach(Self.modes, id: \.0) { mode, title in
                    Button(title) { Task { await model.run("Mode change failed") { try await $0.post("api/vision/mode", ["mode": mode]) } } }
                        .buttonStyle(SmallButtonStyle(selected: v["mode"].string == mode))
                }
            }
        }
    }
}

struct BluetoothPanel: View {
    @EnvironmentObject var model: AppModel
    @Environment(LiveData.self) private var live
    @State private var devices: [JSON] = []
    @State private var scanning = false
    @State private var working = Set<String>()
    @State private var showNameless = false
    @State private var note = "Put the gamepad or speaker into pairing mode first."
    @State private var removing: JSON?

    var body: some View {
        // phones, watches and trackers advertise without a name; fold them away
        let nameless = devices.filter { $0["named"].bool == false && $0["paired"].bool != true }
        let shown = showNameless ? devices : devices.filter { $0["named"].bool != false || $0["paired"].bool == true }
        Panel {
            PanelHeader("Bluetooth") {
                Spacer()
                Button("Search (20 s)") { Task { await scan() } }.buttonStyle(SmallButtonStyle(kind: .primary)).disabled(scanning)
            }
            Note(note)
            if shown.isEmpty { Note(devices.isEmpty ? "No devices yet. Search first." : "No device with a name found. Is the device in pairing mode?") }
            ForEach(shown.indices, id: \.self) { row(shown[$0]) }
            if !nameless.isEmpty {
                Button(showNameless ? "Hide devices without a name" : "\(nameless.count) without a name (phones, trackers …): show") { showNameless.toggle() }
                    .buttonStyle(SmallButtonStyle())
            }
        }
        .task { await load() }
        .onChange(of: live.bluetooth.id) { finished(live.bluetooth.message) }
        .confirmationDialog("Remove \(removing?["name"].string ?? "")? It has to be paired again.", isPresented: Binding(shows: $removing),
                            titleVisibility: .visible, presenting: removing) { device in
            Button("Remove", role: .destructive) { removing = nil; Task { await act("remove", device) } }
            Button("Cancel", role: .cancel) { removing = nil }
        }
    }

    private func row(_ d: JSON) -> some View {
        let mac = d["mac"].string ?? "", paired = d["paired"].bool == true, connected = d["connected"].bool == true, busy = working.contains(mac)
        return VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Circle().fill(connected ? Theme.ok : paired ? Theme.warn : Theme.muted).frame(width: 8, height: 8)
                Text(d["name"].string ?? mac).font(.system(size: 14, weight: .semibold)).foregroundStyle(Theme.text)
                if d["gamepad"].bool == true { Tag("gamepad") } else if d["icon"].string?.hasPrefix("audio") == true { Tag("speaker") }
            }
            Text([mac, busy ? "working…" : connected ? "connected" : paired ? "paired" : "found", d["battery"].int.map { "battery \($0) %" }].compactMap { $0 }.joined(separator: " · "))
                .font(.system(size: 11, design: .monospaced)).foregroundStyle(Theme.muted)
            HStack(spacing: 8) {
                if !paired { Button("Pair") { Task { await act("pair", d) } }.buttonStyle(SmallButtonStyle(kind: .primary)) }
                else if !connected { Button("Connect") { Task { await act("connect", d) } }.buttonStyle(SmallButtonStyle(kind: .primary)) }
                else { Button("Disconnect") { Task { await act("disconnect", d) } }.buttonStyle(SmallButtonStyle()) }
                if paired { Button("Remove") { removing = d }.buttonStyle(SmallButtonStyle(kind: .danger)) }
            }
            .disabled(busy)
        }
        .padding(.vertical, 4)
    }

    private func load() async {
        await model.run("Bluetooth") { client in
            let data = try await client.get("api/bluetooth")
            devices = data["devices"].array
            scanning = data["scanning"].bool ?? false
        }
    }

    private func scan() async {
        scanning = true
        note = "Searching for 20 s…"
        if !(await model.run("Search failed", { try await $0.post("api/bluetooth/scan", ["seconds": 20]) })) {
            scanning = false
            note = "Search failed."
        }
    }

    /// Pairing and connecting take a while: the result arrives as a "bluetooth" event.
    private func act(_ action: String, _ device: JSON) async {
        guard let mac = device["mac"].string else { return }
        working.insert(mac)
        var pending = false
        let sent = await model.run("\(action) failed") { pending = try await $0.post("api/bluetooth/\(action)", ["mac": mac], timeout: 60)["pending"].bool ?? false }
        if sent, pending { model.notice = action == "pair" ? "Pairing… keep the device in pairing mode" : "Connecting…"; return }
        working.remove(mac)
        if sent { await load() }
    }

    private func finished(_ message: JSON) {
        if let mac = message["mac"].string { working.remove(mac) }
        let action = message["action"].string ?? "Bluetooth"
        if action == "scan" {
            scanning = false
            note = "Search finished."
        } else if message["result"].exists, message["result"]["ok"].bool != true {
            model.message = "\(action) failed: \(message["result"]["error"].string ?? "unknown error")"
        } else {
            model.notice = "\(action): done"
        }
        if message["devices"].exists { devices = message["devices"].array } else { Task { await load() } }
    }
}

/// Shows what the gamepad paired with the robot sends, e.g. for [manual] buttons in arbiter.toml.
struct GamepadPanel: View {
    @Environment(LiveData.self) private var live

    var body: some View {
        let pad = live.gamepad
        Panel {
            PanelHeader("Gamepad test")
            Note("Press buttons on the gamepad paired with the robot to see their names. The robot drives with the left stick, or the D-pad while the stick is centered.")
            TileGrid(tiles: [
                Tile(label: "Drive x / y", value: pair(pad["x"], pad["y"])),
                Tile(label: "D-pad", value: dpad(pad["dpad"])),
                Tile(label: "Right stick", value: pair(pad["rx"], pad["ry"])),
                Tile(label: "Pressed", value: pad["buttons"].strings.isEmpty ? "–" : pad["buttons"].strings.joined(separator: ", ")),
                Tile(label: "Last pressed", value: live.lastButton ?? "–"),
            ])
        }
    }

    private func pair(_ x: JSON, _ y: JSON) -> String { "\(Fmt.number(x.double ?? 0, 2)) / \(Fmt.number(y.double ?? 0, 2))" }

    private func dpad(_ d: JSON) -> String {
        let x = d[0].double ?? 0, y = d[1].double ?? 0
        let parts = [y < 0 ? "up" : y > 0 ? "down" : nil, x < 0 ? "left" : x > 0 ? "right" : nil].compactMap { $0 }
        return parts.isEmpty ? "–" : parts.joined(separator: " + ")
    }
}
