import SwiftUI

/// Colors and type of the web UI (after the PiCrawler card on bernd-zuther.de):
/// dark workshop look, amber accent, monospaced labels.
enum Theme {
    static let deep = Color(hex: 0x14161D)
    static let deep2 = Color(hex: 0x0D0F14)
    static let background = Color(hex: 0x14161D)
    static let panel = Color(hex: 0x1C1F28)
    static let text = Color(hex: 0xF4F1EA)
    static let muted = Color(hex: 0xB3B6C2)
    static let accent = Color(hex: 0xFFB020)
    static let accent2 = Color(hex: 0xFFC555)
    /// Status green: amber is the brand accent and too close to `warn`.
    static let ok = Color(hex: 0x3DD68C)
    static let warn = Color(hex: 0xFF8A3D)
    static let bad = Color(hex: 0xFF5F57)
    static let stop = Color(hex: 0xE5484D)
    static let border = Color.white.opacity(0.10)

    static let accentGradient = LinearGradient(colors: [accent, accent2], startPoint: .leading, endPoint: .trailing)

    /// Section label like the web UI's eyebrows: CAMERA, DRIVE …
    static func eyebrow(_ text: String) -> some View {
        Text(text.uppercased())
            .font(.system(size: 12, weight: .semibold, design: .monospaced))
            .tracking(1.5)
            .foregroundStyle(accent)
    }
}

extension Color {
    init(hex: UInt32) {
        self.init(red: Double((hex >> 16) & 0xFF) / 255, green: Double((hex >> 8) & 0xFF) / 255,
                  blue: Double(hex & 0xFF) / 255)
    }
}

extension View {
    /// No auto-capitalization or autocorrect (user names, addresses).
    func plainInput() -> some View {
        #if os(iOS)
        return self.textInputAutocapitalization(.never).autocorrectionDisabled()
        #else
        return self.autocorrectionDisabled()
        #endif
    }
}

/// Card like `.panel` in the web UI.
struct Panel<Content: View>: View {
    @ViewBuilder var content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 14) { content }
            .padding(18)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Theme.panel, in: RoundedRectangle(cornerRadius: 14))
            .overlay(RoundedRectangle(cornerRadius: 14).stroke(Theme.border))
    }
}

/// Pill with a status dot, like `.chip` on the remote page.
struct Chip: View {
    let text: String
    var level: Level = .neutral

    var body: some View {
        HStack(spacing: 7) {
            Circle().fill(level.color).frame(width: 8, height: 8)
            Text(text).font(.system(size: 12, design: .monospaced))
        }
        .foregroundStyle(Theme.text)
        .padding(.horizontal, 11).padding(.vertical, 5)
        .overlay(Capsule().stroke(Color.white.opacity(0.2)))
    }
}

struct OutlineButtonStyle: ButtonStyle {
    @Environment(\.isEnabled) private var enabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 15, weight: .medium))
            .foregroundStyle(Theme.text)
            .frame(maxWidth: .infinity, minHeight: 44)
            .background(configuration.isPressed ? Theme.accent.opacity(0.15) : .clear,
                        in: RoundedRectangle(cornerRadius: 8))
            .overlay(RoundedRectangle(cornerRadius: 8)
                .stroke(configuration.isPressed ? Theme.accent : Color.white.opacity(0.2)))
            .contentShape(Rectangle())
            .opacity(enabled ? 1 : 0.45)
    }
}

struct PrimaryButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 16, weight: .semibold))
            .foregroundStyle(Color(hex: 0x101018))
            .frame(maxWidth: .infinity, minHeight: 48)
            .background(Theme.accent.opacity(configuration.isPressed ? 0.8 : 1), in: RoundedRectangle(cornerRadius: 8))
    }
}

struct StopButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 20, weight: .bold, design: .monospaced))
            .tracking(2)
            .foregroundStyle(.white)
            .frame(maxWidth: .infinity, minHeight: 56)
            .background(Theme.stop.opacity(configuration.isPressed ? 0.85 : 1), in: RoundedRectangle(cornerRadius: 10))
    }
}

/// How good a value is; the colours are the style guide's status colours.
enum Level: Equatable {
    case ok, warn, bad, neutral

    var color: Color {
        switch self {
        case .ok: return Theme.ok
        case .warn: return Theme.warn
        case .bad: return Theme.bad
        case .neutral: return Theme.muted
        }
    }

    /// From `warn` on orange, from `bad` on red (or downwards, for values that should be high).
    init(_ value: Double?, warn: Double, bad: Double, lowIsBad: Bool = false) {
        guard let value else { self = .neutral; return }
        if lowIsBad { self = value <= bad ? .bad : value <= warn ? .warn : .ok }
        else { self = value >= bad ? .bad : value >= warn ? .warn : .ok }
    }
}

/// Eyebrow title with something behind it (tag, button).
struct PanelHeader<Trailing: View>: View {
    let title: String
    @ViewBuilder var trailing: Trailing

    init(_ title: String, @ViewBuilder trailing: () -> Trailing = { EmptyView() }) {
        self.title = title
        self.trailing = trailing()
    }

    var body: some View {
        HStack(spacing: 10) {
            Theme.eyebrow(title).fixedSize()
            HStack(spacing: 10) { trailing }.frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

/// Small pill like `.tag` in the web UI.
struct Tag: View {
    let text: String
    var color = Theme.accent

    init(_ text: String, color: Color = Theme.accent) {
        self.text = text
        self.color = color
    }

    var body: some View {
        Text(text)
            .font(.system(size: 11, design: .monospaced))
            .lineLimit(1).minimumScaleFactor(0.75)
            .padding(.horizontal, 9).padding(.vertical, 2)
            .background(color.opacity(0.1), in: Capsule())
            .overlay(Capsule().stroke(color.opacity(0.35)))
            .foregroundStyle(Theme.text)
    }
}

/// Explanation under a panel.
struct Note: View {
    let text: String
    init(_ text: String) { self.text = text }
    var body: some View {
        Text(text).font(.system(size: 12)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
    }
}

/// Label, value with a status dot, and a detail line, like `.tile`.
struct Tile: View {
    let label: String
    let value: String
    var level: Level = .neutral
    var detail: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(label.uppercased()).font(.system(size: 10, design: .monospaced)).tracking(0.8).foregroundStyle(Theme.muted)
            HStack(spacing: 7) {
                Circle().fill(level.color).frame(width: 8, height: 8)
                Text(value).font(.system(size: 14, weight: .semibold)).foregroundStyle(Theme.text)
            }
            if let detail, !detail.isEmpty {
                Text(detail).font(.system(size: 11)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(11)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(Theme.deep2, in: RoundedRectangle(cornerRadius: 10))
        .accessibilityElement(children: .combine)
    }
}

/// Tiles side by side, as many as fit.
struct TileGrid: View {
    let tiles: [Tile]
    var body: some View {
        LazyVGrid(columns: [GridItem(.adaptive(minimum: 148), spacing: 10)], spacing: 10) {
            ForEach(tiles, id: \.label) { $0 }
        }
    }
}

/// Compact button for rows and toolbars.
struct SmallButtonStyle: ButtonStyle {
    enum Kind { case normal, primary, danger }
    var kind = Kind.normal
    var selected = false
    @Environment(\.isEnabled) private var enabled

    func makeBody(configuration: Configuration) -> some View {
        let edge = kind == .danger ? Theme.bad : selected || kind == .primary ? Theme.accent : Color.white.opacity(0.2)
        configuration.label
            .font(.system(size: 13, weight: .medium))
            .lineLimit(1)
            .foregroundStyle(kind == .primary ? Color(hex: 0x101018) : Theme.text)
            .padding(.horizontal, 12)
            .frame(minHeight: 34)
            .background(kind == .primary ? Theme.accent : selected || configuration.isPressed ? Theme.accent.opacity(0.15) : .clear,
                        in: RoundedRectangle(cornerRadius: 8))
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(edge))
            .contentShape(Rectangle())
            .opacity(enabled ? 1 : 0.45)
    }
}

/// Text field on the dark panel colour.
struct FieldStyle: TextFieldStyle {
    func _body(configuration: TextField<Self._Label>) -> some View {
        configuration
            .font(.system(size: 15))
            .foregroundStyle(Theme.text)
            .padding(.horizontal, 11).padding(.vertical, 9)
            .background(Theme.deep2, in: RoundedRectangle(cornerRadius: 8))
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.white.opacity(0.2)))
    }
}

extension Binding where Value == Bool {
    /// For dialogs about an item: shown while there is one, dismissing clears it.
    init<T>(shows item: Binding<T?>) {
        self.init(get: { item.wrappedValue != nil }, set: { if !$0 { item.wrappedValue = nil } })
    }
}

/// The system share sheet (save to Files, AirDrop …) for a downloaded file.
struct ShareItem: Identifiable {
    let url: URL
    var id: URL { url }
}

struct ShareSheet: UIViewControllerRepresentable {
    let item: ShareItem
    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: [item.url], applicationActivities: nil)
    }
    func updateUIViewController(_ controller: UIActivityViewController, context: Context) {}
}
