import SwiftUI

/// The pages of the web UI. Viewers get the live page and the log, as in the browser.
enum Page: String, CaseIterable, Identifiable {
    case live, remote, log, videos, speech, system, admin, mqtt

    var id: String { rawValue }
    var title: String { self == .mqtt ? "MQTT" : rawValue.capitalized }
    var adminOnly: Bool { self != .live && self != .log }
}

/// Connected: header with battery and STOP, page tabs, and the page. STOP stays in reach on every page.
struct MainView: View {
    @EnvironmentObject var model: AppModel
    @Environment(LiveData.self) private var live
    let robot: Robot
    @State private var page = MainView.firstPage

    private static var firstPage: Page {
        #if DEBUG
        if let name = ProcessInfo.processInfo.environment["PICRAWLER_PAGE"], let page = Page(rawValue: name) { return page }
        #endif
        return .live
    }

    private var pages: [Page] { Page.allCases.filter { model.isAdmin || !$0.adminOnly } }

    var body: some View {
        VStack(spacing: 0) {
            topBar
            tabs
            content.frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .overlay(alignment: .bottom) { toast }
        .onChange(of: model.isAdmin) { if !pages.contains(page) { page = .live } }
    }

    @ViewBuilder private var content: some View {
        switch pages.contains(page) ? page : .live {
        case .live: LiveView(showLog: { page = .log })
        case .remote: RemoteView()
        case .log: LogView()
        case .videos: VideosView()
        case .speech: SpeechView()
        case .system: SystemView()
        case .admin: AdminView()
        case .mqtt: MQTTView()
        }
    }

    private var topBar: some View {
        HStack(spacing: 10) {
            RobotMark().frame(width: 32, height: 32)
            VStack(alignment: .leading, spacing: 0) {
                Text("PiCrawler").font(.system(size: 16, weight: .bold)).foregroundStyle(Theme.text)
                HStack(spacing: 5) {
                    Circle().fill(live.linkUp ? Theme.ok : Theme.bad).frame(width: 7, height: 7)
                        .accessibilityLabel(live.linkUp ? "live connection" : "connection lost")
                    Text("picrawler@\(robot.host)").font(.system(size: 11, design: .monospaced)).foregroundStyle(Theme.muted)
                        .lineLimit(1).truncationMode(.middle)
                }
            }
            Spacer()
            if live.recording.active {
                Text("● REC").font(.system(size: 12, weight: .bold, design: .monospaced)).foregroundStyle(Theme.bad)
            }
            if let battery = live.battery {
                BatteryPill(percent: battery["percent"].int ?? 0, level: battery["level"].string ?? "ok")
            }
            Menu {
                if let me = model.me { Text(me.user == me.role ? me.user : "\(me.user) (\(me.role))") }
                Button("Disconnect") { model.disconnect() }
                Button("Forget this robot", role: .destructive) { model.disconnect(forget: true) }
            } label: {
                Image(systemName: "ellipsis.circle").font(.system(size: 22)).foregroundStyle(Theme.muted)
            }
            .accessibilityLabel("Connection")
            Button("STOP") { model.stop() }
                .font(.system(size: 14, weight: .bold, design: .monospaced))
                .foregroundStyle(.white)
                .padding(.horizontal, 14).padding(.vertical, 8)
                .background(Theme.stop, in: RoundedRectangle(cornerRadius: 8))
                .keyboardShortcut(.escape, modifiers: [])
        }
        .padding(.horizontal, 16).padding(.vertical, 8)
    }

    private var tabs: some View {
        ScrollViewReader { proxy in
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 4) {
                    ForEach(pages) { item in
                        Button { page = item } label: {
                            Text(item.title)
                                .font(.system(size: 14, weight: item == page ? .semibold : .regular))
                                .foregroundStyle(item == page ? Theme.text : Theme.muted)
                                .padding(.horizontal, 12).frame(minHeight: 40)
                                .overlay(alignment: .bottom) {
                                    Rectangle().fill(item == page ? Theme.accent : .clear).frame(height: 2)
                                }
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .accessibilityAddTraits(item == page ? .isSelected : [])
                        .id(item)
                    }
                }
                .padding(.horizontal, 8)
            }
            .onAppear { proxy.scrollTo(page, anchor: .center) }
            .onChange(of: page) { withAnimation { proxy.scrollTo(page, anchor: .center) } }
        }
        .overlay(alignment: .bottom) { Rectangle().fill(Theme.border).frame(height: 1) }
    }

    @ViewBuilder private var toast: some View {
        if let text = model.message ?? model.notice {
            let failed = model.message != nil
            Text(text)
                .font(.system(size: 13, design: .monospaced))
                .foregroundStyle(Theme.text)
                .padding(12)
                .background(Theme.deep2, in: RoundedRectangle(cornerRadius: 10))
                .overlay(RoundedRectangle(cornerRadius: 10).stroke(failed ? Theme.bad : Theme.accent.opacity(0.5)))
                .padding()
                .onTapGesture { model.message = nil; model.notice = nil }
                .task(id: text) {
                    try? await Task.sleep(for: .seconds(failed ? 6 : 2.5))
                    guard !Task.isCancelled else { return }
                    model.message = nil
                    model.notice = nil
                }
        }
    }
}

/// Scrolling page body: two columns when there is room, else one below the other.
struct PageColumns<Main: View, Side: View>: View {
    var sideWidth: CGFloat = 0.38
    @ViewBuilder var main: Main
    @ViewBuilder var side: Side

    var body: some View {
        GeometryReader { geo in
            ScrollView {
                if geo.size.width > 700 {
                    HStack(alignment: .top, spacing: 18) {
                        VStack(spacing: 18) { main }.frame(maxWidth: .infinity)
                        VStack(spacing: 18) { side }.frame(width: geo.size.width * sideWidth)
                    }
                    .padding(18)
                } else {
                    VStack(spacing: 14) { main; side }.padding(14)
                }
            }
            .scrollDismissesKeyboard(.interactively)
        }
    }
}

extension PageColumns where Side == EmptyView {
    /// One column, not wider than readable.
    static func single(@ViewBuilder _ content: @escaping () -> Main) -> some View {
        ScrollView {
            VStack(spacing: 14) { content() }.padding(14).frame(maxWidth: 1000).frame(maxWidth: .infinity)
        }
        .scrollDismissesKeyboard(.interactively)
    }
}

/// Chips that wrap onto the next line when the row is full.
struct FlowChips: View {
    let items: [Chip]
    var body: some View {
        FlowLayout(spacing: 8) { ForEach(items.indices, id: \.self) { items[$0] } }
    }
}

struct FlowLayout: Layout {
    var spacing: CGFloat = 8

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let rows = arrange(width: proposal.width ?? .infinity, subviews: subviews)
        let height = rows.map(\.height).reduce(0, +) + spacing * CGFloat(max(0, rows.count - 1))
        let width = rows.map(\.width).max() ?? 0
        return CGSize(width: proposal.width ?? width, height: height)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        var y = bounds.minY
        for row in arrange(width: bounds.width, subviews: subviews) {
            var x = bounds.minX
            for index in row.indices {
                let size = subviews[index].sizeThatFits(.unspecified)
                subviews[index].place(at: CGPoint(x: x, y: y), proposal: ProposedViewSize(size))
                x += size.width + spacing
            }
            y += row.height + spacing
        }
    }

    private struct Row { var indices: [Int] = []; var width: CGFloat = 0; var height: CGFloat = 0 }

    private func arrange(width: CGFloat, subviews: Subviews) -> [Row] {
        var rows = [Row()]
        for (index, subview) in subviews.enumerated() {
            let size = subview.sizeThatFits(.unspecified)
            if !rows[rows.count - 1].indices.isEmpty, rows[rows.count - 1].width + spacing + size.width > width {
                rows.append(Row())
            }
            var row = rows[rows.count - 1]
            row.width += (row.indices.isEmpty ? 0 : spacing) + size.width
            row.height = max(row.height, size.height)
            row.indices.append(index)
            rows[rows.count - 1] = row
        }
        return rows
    }
}

struct BatteryPill: View {
    let percent: Int
    let level: String

    var body: some View {
        HStack(spacing: 5) {
            ZStack(alignment: .leading) {
                RoundedRectangle(cornerRadius: 3).stroke(color, lineWidth: 1.5).frame(width: 24, height: 12)
                RoundedRectangle(cornerRadius: 1.5).fill(color)
                    .frame(width: max(0, min(20, 20 * Double(percent) / 100)), height: 8).padding(.leading, 2)
            }
            Text("\(percent)%").font(.system(size: 12, design: .monospaced)).foregroundStyle(color)
        }
    }

    private var color: Color { level == "critical" ? Theme.bad : level == "low" ? Theme.warn : Theme.ok }
}
