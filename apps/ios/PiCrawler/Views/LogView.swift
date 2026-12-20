import SwiftUI

/// One entry of the object log.
struct LogRowView: View {
    let row: LogRow

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 8) {
                Text(row.label).font(.system(size: 14, weight: .semibold)).foregroundStyle(Theme.text)
                if row.event { Tag("event") }
            }
            Text(row.summary).font(.system(size: 12)).foregroundStyle(Theme.muted)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .combine)
    }
}

/// What the robot saw and did, filtered on the server; new entries appear on top.
struct LogView: View {
    @EnvironmentObject var model: AppModel
    @Environment(LiveData.self) private var live
    @State private var rows: [LogRow] = []
    @State private var labels: [String] = []
    @State private var label = ""
    @State private var kind = ""
    @State private var minScore = 0.0
    @State private var useSince = false
    @State private var since = Calendar.current.startOfDay(for: Date())
    @State private var useUntil = false
    @State private var until = Date()
    @State private var follow = true
    @State private var loaded = false
    @State private var export: ShareItem?

    private static let limit = 500

    private var query: [String: String] {
        var q = [String: String]()
        if !label.isEmpty { q["label"] = label }
        if !kind.isEmpty { q["kind"] = kind }
        if minScore > 0 { q["min_score"] = String(format: "%.2f", minScore) }
        if useSince { q["since"] = String(since.timeIntervalSince1970) }
        if useUntil { q["until"] = String(until.timeIntervalSince1970) }
        return q
    }

    var body: some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 12) {
                filters
                HStack {
                    Text(loaded ? "\(rows.count) entries" + (rows.count >= Self.limit ? " (newest \(Self.limit))" : "") : "Loading…")
                        .font(.system(size: 12, design: .monospaced)).foregroundStyle(Theme.muted)
                    Spacer()
                    Button("CSV") { Task { await exportCSV() } }.buttonStyle(SmallButtonStyle())
                }
                ForEach(rows) { row in
                    LogRowView(row: row)
                    Rectangle().fill(Theme.border).frame(height: 1)
                }
            }
            .padding(14)
            .frame(maxWidth: 1000).frame(maxWidth: .infinity)
        }
        .refreshable { await load() }
        .task { labels = (try? await model.client?.get("api/log/labels").strings) ?? [] }
        .task(id: query) {
            try? await Task.sleep(for: .milliseconds(250))        // while the score slider moves
            if !Task.isCancelled { await load() }
        }
        .onChange(of: live.lastLog?.id) { merge() }
        .onChange(of: live.lastLog?.end) { merge() }
        .sheet(item: $export) { ShareSheet(item: $0) }
    }

    private var filters: some View {
        Panel {
            PanelHeader("Object log") {
                Spacer()
                Button("Live") { follow.toggle() }.buttonStyle(SmallButtonStyle(selected: follow))
            }
            FlowLayout(spacing: 10) {
                Picker("Label", selection: $label) {
                    Text("All labels").tag("")
                    ForEach(labels, id: \.self) { Text($0).tag($0) }
                }
                Picker("Kind", selection: $kind) {
                    Text("Sightings and events").tag("")
                    Text("Sightings").tag("sighting")
                    Text("Events").tag("event")
                }
            }
            .pickerStyle(.menu)
            HStack {
                Text("Min score \(String(format: "%.2f", minScore))").font(.system(size: 13)).foregroundStyle(Theme.muted)
                Slider(value: $minScore, in: 0...1, step: 0.05).accessibilityLabel("Minimum score")
            }
            bound("From", on: $useSince, date: $since)
            bound("To", on: $useUntil, date: $until)
        }
    }

    private func bound(_ title: String, on: Binding<Bool>, date: Binding<Date>) -> some View {
        HStack {
            Toggle(title, isOn: on).font(.system(size: 14)).foregroundStyle(Theme.muted).fixedSize()
            Spacer()
            if on.wrappedValue { DatePicker(title, selection: date).labelsHidden() }
        }
    }

    private func load() async {
        await model.run("Log") { rows = try await $0.get("api/log", query).array.compactMap(LogRow.init) }
        loaded = true
    }

    /// A new or finished entry, if it passes the filters; a fixed end time means "not live".
    private func merge() {
        guard follow, loaded, let row = live.lastLog, row.dbID != nil else { return }
        if let index = rows.firstIndex(where: { $0.id == row.id }) { rows[index] = row; return }
        guard !useUntil, label.isEmpty || label == row.label, kind.isEmpty || (kind == "event") == row.event,
              row.event || (row.score ?? 0) >= minScore else { return }
        rows.insert(row, at: 0)
    }

    private func exportCSV() async {
        await model.run("CSV") { export = ShareItem(url: try await $0.download("api/log.csv", query, as: "picrawler-log.csv")) }
    }
}
