import SwiftUI

/// Read-only view of everything under the robot's MQTT prefix, through the web service.
struct MQTTView: View {
    struct Message: Identifiable {
        let id: Int
        let topic, payload: String
        let retain: Bool
        let qos, size: Int
        let time: Date

        init?(_ json: JSON) {
            guard let seq = json["seq"].int, let topic = json["topic"].string else { return nil }
            id = seq
            self.topic = topic
            retain = json["retain"].bool ?? false
            qos = json["qos"].int ?? 0
            size = json["size"].int ?? 0
            time = json["ts"].date ?? Date()
            payload = json["payload"].string ?? ""
        }

        /// Short JSON stays on one line, longer is indented.
        var pretty: String {
            guard payload.count > 120, let value = try? JSONSerialization.jsonObject(with: Data(payload.utf8)),
                  let data = try? JSONSerialization.data(withJSONObject: value, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
            else { return payload }
            return String(decoding: data, as: UTF8.self)
        }
    }

    @EnvironmentObject var model: AppModel
    @State private var counts: [String: Int] = [:]
    @State private var retained = Set<String>()
    @State private var prefix = ""
    @State private var selected = ""            // "" = all topics
    @State private var open = Set<String>()
    @State private var messages: [Message] = []
    @State private var filter = ""
    @State private var exact = false
    @State private var hideHeartbeat = true
    @State private var paused = false
    @State private var rate = 0.0
    @State private var clearing = false

    private static let maxShown = 200
    private struct Query: Equatable { let topic: String; let exact, hide, paused: Bool; let filter: String }

    var body: some View {
        PageColumns(sideWidth: 0.6) { treePanel } side: { messagePanel }
            .task { await follow() }
            .task(id: Query(topic: selected, exact: exact, hide: hideHeartbeat, paused: paused, filter: filter)) {
                try? await Task.sleep(for: .milliseconds(200))
                if !Task.isCancelled, !paused { await loadMessages() }
            }
            .confirmationDialog("Clear the recorded MQTT messages?", isPresented: $clearing, titleVisibility: .visible) {
                Button("Clear", role: .destructive) { Task { await clear() } }
            }
    }

    // MARK: topics

    private struct Node: Identifiable { let id: String; let name: String; let depth: Int; let count: Int; let parent: Bool }

    /// The visible part of the topic tree; first-level topics start closed.
    private var nodes: [Node] {
        var sums = [String: Int](), parents = Set<String>()
        for (topic, count) in counts {
            let parts = topic.split(separator: "/", omittingEmptySubsequences: false).map(String.init)
            for n in 1...parts.count {
                let path = parts[0..<n].joined(separator: "/")
                sums[path, default: 0] += count
                if n < parts.count { parents.insert(path) }
            }
        }
        return sums.keys.map { $0.split(separator: "/", omittingEmptySubsequences: false).map(String.init) }
            .sorted { $0.lexicographicallyPrecedes($1) }
            .filter { parts in (1..<max(1, parts.count)).allSatisfy { open.contains(parts[0..<$0].joined(separator: "/")) } }
            .map { parts in
                let path = parts.joined(separator: "/")
                return Node(id: path, name: parts.last ?? path, depth: parts.count - 1, count: sums[path] ?? 0, parent: parents.contains(path))
            }
    }

    private var treePanel: some View {
        Panel {
            PanelHeader("Topics") { Text(prefix).font(.system(size: 11, design: .monospaced)).foregroundStyle(Theme.muted).lineLimit(1) }
            VStack(alignment: .leading, spacing: 0) {
                topicRow("", "All topics", 0, counts.values.reduce(0, +), false)
                ForEach(nodes) { topicRow($0.id, $0.name, $0.depth, $0.count, $0.parent) }
            }
        }
    }

    private func topicRow(_ path: String, _ name: String, _ depth: Int, _ count: Int, _ parent: Bool) -> some View {
        HStack(spacing: 6) {
            Button { if open.contains(path) { open.remove(path) } else { open.insert(path) } } label: {
                Image(systemName: open.contains(path) ? "chevron.down" : "chevron.right").font(.system(size: 11)).frame(width: 28, height: 36)
            }
            .opacity(parent ? 1 : 0).disabled(!parent).accessibilityHidden(!parent)
            .accessibilityLabel(open.contains(path) ? "Close \(name)" : "Open \(name)")
            Button { selected = path } label: {
                HStack {
                    Text(name).font(.system(size: 13, weight: path == selected ? .bold : .regular, design: .monospaced))
                        .foregroundStyle(path == selected ? Theme.accent : retained.contains(path) ? Theme.accent2 : Theme.text)
                    Spacer()
                    Text(verbatim: "\(count)").font(.system(size: 11, design: .monospaced)).foregroundStyle(Theme.muted)
                }
                .frame(minHeight: 36).contentShape(Rectangle())
            }
            .buttonStyle(.plain)
        }
        .padding(.leading, CGFloat(depth) * 16)
    }

    // MARK: messages

    private var messagePanel: some View {
        Panel {
            PanelHeader(selected.isEmpty ? "All topics" : "Messages") {
                Spacer()
                Text("\(Fmt.number(rate, 1)) msg/s").font(.system(size: 11, design: .monospaced)).foregroundStyle(Theme.muted)
            }
            if !selected.isEmpty { Text(selected).font(.system(size: 13, design: .monospaced)).foregroundStyle(Theme.text) }
            TextField("Filter text in topic or payload", text: $filter).textFieldStyle(FieldStyle()).plainInput()
            FlowLayout(spacing: 8) {
                Button("This topic only") { exact.toggle() }.buttonStyle(SmallButtonStyle(selected: exact)).disabled(selected.isEmpty)
                Button("Hide heartbeat") { hideHeartbeat.toggle() }.buttonStyle(SmallButtonStyle(selected: hideHeartbeat))
                Button(paused ? "Resume" : "Pause") { paused.toggle() }.buttonStyle(SmallButtonStyle(selected: paused))
                Button("Clear") { clearing = true }.buttonStyle(SmallButtonStyle(kind: .danger))
            }
            Note("Read-only. Retained messages are marked.")
            LazyVStack(alignment: .leading, spacing: 12) {
                ForEach(messages) { m in
                    VStack(alignment: .leading, spacing: 4) {
                        Button(m.topic) { selected = m.topic }.font(.system(size: 13, weight: .semibold, design: .monospaced)).foregroundStyle(Theme.text)
                        HStack(spacing: 6) {
                            Text(verbatim: "\(Fmt.time(m.time)) · QoS \(m.qos) · \(m.size) B").font(.system(size: 11, design: .monospaced)).foregroundStyle(Theme.muted)
                            if m.retain { Tag("retained") }
                        }
                        Text(m.pretty).font(.system(size: 11, design: .monospaced)).foregroundStyle(Theme.text)
                            .lineLimit(40).textSelection(.enabled)
                            .padding(8).frame(maxWidth: .infinity, alignment: .leading)
                            .background(Theme.deep2, in: RoundedRectangle(cornerRadius: 8))
                    }
                }
            }
        }
    }

    private func matches(_ m: Message) -> Bool {
        if hideHeartbeat, m.topic == "cmd/heartbeat", selected != m.topic { return false }
        if !selected.isEmpty, m.topic != selected, exact || !m.topic.hasPrefix(selected + "/") { return false }
        let q = filter.trimmingCharacters(in: .whitespaces)
        return q.isEmpty || m.topic.localizedCaseInsensitiveContains(q) || m.payload.localizedCaseInsensitiveContains(q)
    }

    private func loadTopics() async throws {
        guard let client = model.client else { return }
        let data = try await client.get("api/mqtt/topics")
        prefix = data["prefix"].string ?? ""
        counts = [:]
        retained = []
        for t in data["topics"].array {
            guard let topic = t["topic"].string else { continue }
            counts[topic] = t["count"].int ?? 0
            if t["retain"].bool == true { retained.insert(topic) }
        }
    }

    private func loadMessages() async {
        await model.run("MQTT") { client in
            let list = try await client.get("api/mqtt/messages", ["topic": selected, "subtree": exact ? "0" : "1", "limit": "300"])
            messages = Array(list.array.compactMap(Message.init).filter(matches).prefix(Self.maxShown))
        }
    }

    /// Live messages, shown in batches: the robot sends dozens a second.
    private func follow() async {
        guard let client = model.client else { return }
        while !Task.isCancelled {
            do {
                try await loadTopics()
                var batch: [Message] = [], received = 0, shown = Date(), measured = Date()
                for try await (event, data) in client.events("api/mqtt/events") {
                    guard event == "mqtt", let m = Message(data) else { continue }
                    received += 1
                    batch.append(m)
                    let now = Date()
                    guard now.timeIntervalSince(shown) >= 0.4 else { continue }
                    shown = now
                    show(batch)
                    batch = []
                    if now.timeIntervalSince(measured) >= 2 {
                        rate = Double(received) / now.timeIntervalSince(measured)
                        received = 0
                        measured = now
                    }
                }
            } catch {}
            rate = 0
            try? await Task.sleep(for: .seconds(3))
        }
    }

    private func show(_ batch: [Message]) {
        var counts = counts, retained = retained
        for m in batch {
            counts[m.topic, default: 0] += 1
            if m.retain { retained.insert(m.topic) } else { retained.remove(m.topic) }
        }
        self.counts = counts
        if retained != self.retained { self.retained = retained }
        guard !paused else { return }
        let newest = messages.first?.id ?? 0
        let new = batch.filter { $0.id > newest && matches($0) }
        if !new.isEmpty { messages = Array((new.reversed() + messages).prefix(Self.maxShown)) }
    }

    private func clear() async {
        if await model.run("Clear", { try await $0.post("api/mqtt/clear") }) {
            counts = [:]
            retained = []
            messages = []
        }
    }
}
