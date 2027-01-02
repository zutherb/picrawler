import SwiftUI

/// Current values as tiles, the last hour as line charts, the hardware check and the compass.
struct SystemView: View {
    @EnvironmentObject var model: AppModel
    @Environment(LiveData.self) private var live
    @Environment(\.horizontalSizeClass) private var sizeClass
    @State private var minutes = 15.0
    @State private var hardware: [Tile] = []
    @State private var hardwareBad = 0
    @State private var checking = false

    var body: some View {
        ScrollView {
            VStack(spacing: 14) {
                nowPanel
                historyPanel
                hardwarePanel
                CompassPanel()
            }
            .padding(14)
            .frame(maxWidth: 1200).frame(maxWidth: .infinity)
        }
        .task { await model.run("Could not load metrics") { live.loadMetrics(try await $0.get("api/metrics")) } }
        .task {
            while !Task.isCancelled {
                await loadHardware()
                try? await Task.sleep(for: .seconds(10))
            }
        }
    }

    private var nowPanel: some View {
        Panel {
            PanelHeader("System") {
                Text(live.metrics.samples.last.map { "last sample \(Fmt.time(Date(timeIntervalSince1970: $0.time)))" } ?? "waiting for a sample")
                    .font(.system(size: 11, design: .monospaced)).foregroundStyle(Theme.muted)
            }
            if let s = live.metrics.samples.last {
                if let alert = Self.alert(s) {
                    Label(alert, systemImage: "exclamationmark.triangle.fill").font(.system(size: 13, weight: .semibold)).foregroundStyle(Theme.bad)
                }
                ForEach(MetricTiles.groups(s), id: \.0) { group, tiles in
                    Text(group).font(.system(size: 12, weight: .semibold)).foregroundStyle(Theme.muted)
                    TileGrid(tiles: tiles)
                }
            }
        }
    }

    private static func alert(_ s: MetricsHistory.Sample) -> String? {
        if s.flag("under_voltage") { return "Under-voltage: the power supply or battery is too weak. Servos and the Robot HAT may stop answering." }
        if s.flag("i2c_errors") { return "\(Fmt.number(s["i2c_errors"])) I2C timeouts in the last 30 s: the Robot HAT does not answer (check the battery)." }
        return nil
    }

    private var historyPanel: some View {
        Panel {
            PanelHeader("History")
            HStack(spacing: 8) {
                ForEach([5.0, 15, 60], id: \.self) { value in
                    Button("\(Int(value)) min") { minutes = value }.buttonStyle(SmallButtonStyle(selected: minutes == value))
                }
            }
            Note("A sample every few seconds, kept in memory for an hour; a restart of the web service starts the history empty. Red bands: under-voltage. Tap a chart to read values, tap the line again to go back to now.")
            // not a lazy grid: its guessed heights make the page jump while scrolling
            let columns = sizeClass == .regular ? 2 : 1
            Grid(horizontalSpacing: 18, verticalSpacing: 22) {
                ForEach(Array(stride(from: 0, to: ChartSpec.all.count, by: columns)), id: \.self) { row in
                    GridRow {
                        ForEach(ChartSpec.all[row..<min(row + columns, ChartSpec.all.count)]) {
                            MetricChart(spec: $0, history: live.metrics, minutes: minutes)
                        }
                    }
                }
            }
        }
    }

    private var hardwarePanel: some View {
        Panel {
            PanelHeader("Hardware") {
                Text(hardware.isEmpty ? "" : hardwareBad > 0 ? "\(hardwareBad) need attention" : "all \(hardware.count) ok")
                    .font(.system(size: 11, design: .monospaced)).foregroundStyle(hardwareBad > 0 ? Theme.warn : Theme.muted)
                Spacer()
                Button("Check again") { Task { checking = true; await loadHardware(fresh: true); checking = false } }
                    .buttonStyle(SmallButtonStyle()).disabled(checking)
            }
            TileGrid(tiles: hardware)
            Note("Device nodes and the camera list on the Pi, plus live data from the services. No I2C or GPIO access from here.")
        }
    }

    private func loadHardware(fresh: Bool = false) async {
        guard let data = try? await model.client?.get("api/system/hardware", fresh ? ["fresh": "1"] : [:]) else { return }
        hardware = data["components"].array.map { c in
            let (value, level): (String, Level) = switch c["status"].string {
            case "ok": ("ok", .ok)
            case "warn": ("check", .warn)
            case "bad": ("problem", .bad)
            default: ("unknown", .neutral)
            }
            return Tile(label: c["name"].string ?? "?", value: value, level: level, detail: c["detail"].string)
        }
        hardwareBad = hardware.filter { $0.level == .bad || $0.level == .warn }.count
    }
}

/// The tiles by topic, limits as in static/system.js.
enum MetricTiles {
    static func groups(_ s: MetricsHistory.Sample) -> [(String, [Tile])] {
        func rate(_ v: Double?) -> String {
            guard let v else { return "–" }
            return v >= 1_048_576 ? Fmt.number(v / 1_048_576, 1, " MB/s") : Fmt.number(v / 1024, 0, " KB/s")
        }
        let throttled = s.flag("throttled"), under = s["under_voltage"]
        return [
            ("Computer", [
                Tile(label: "CPU", value: Fmt.number(s["cpu"], 0, " %"), level: Level(s["cpu"], warn: 70, bad: 90), detail: s["load"].map { "load \(Fmt.number($0, 2))" }),
                Tile(label: "CPU temperature", value: Fmt.number(s["cpu_temp"], 1, " °C"), level: Level(s["cpu_temp"], warn: 70, bad: 80), detail: s["cpu_mhz"].map { Fmt.number($0, 0, " MHz") }),
                fan(s),
                Tile(label: "Memory", value: Fmt.number(s["mem"], 0, " %"), level: Level(s["mem"], warn: 75, bad: 90),
                     detail: [amount(s, "mem_used", "mem_total"), s.flag("swap_used") ? "swap \(Fmt.size(s["swap_used"]))" : nil].compactMap { $0 }.joined(separator: " · ")),
            ]),
            ("Power", [
                Tile(label: "Power supply", value: under == nil ? "–" : under != 0 ? "under-voltage now" : "ok", level: under == nil ? .neutral : under != 0 ? .bad : .ok,
                     detail: throttled ? "CPU throttled" : nil),
                Tile(label: "Battery", value: Fmt.number(s["battery_v"], 2, " V"), level: Level(s["battery_v"], warn: 7.0, bad: 6.6, lowIsBad: true)),
                Tile(label: "Battery current", value: Fmt.number(s["battery_a"], 2, " A"), level: s["battery_a"] == nil ? .neutral : .ok,
                     detail: s["battery_a"].map { a in
                         a < 0 ? "charging" : [s["battery_w"].map { Fmt.number($0, 1, " W") }, s["battery_a_max"].map { "peak \(Fmt.number($0, 2, " A"))" },
                                               s["battery_out_mah"].map { "\(Fmt.number($0)) mAh used since start" }].compactMap { $0 }.joined(separator: " · ")
                     }),
                Tile(label: "I2C timeouts", value: s["i2c_errors"].map { "\(Fmt.number($0)) / 30 s" } ?? "–", level: Level(s["i2c_errors"], warn: 1, bad: 1),
                     detail: s.flag("i2c_errors") ? "Robot HAT not answering" : nil),
            ]),
            ("Vision and \(s.accelerator)", [
                Tile(label: "Vision", value: s["vision_fps"].map { Fmt.number($0, 0, " fps") } ?? "offline", level: s["vision_fps"] == nil ? .warn : .ok,
                     detail: s["inference_ms"].map { "\(Fmt.number($0, 1)) ms per frame" }),
                Tile(label: "\(s.accelerator) busy", value: Fmt.number(s["tpu_busy"], 0, " %"), level: Level(s["tpu_busy"], warn: 80, bad: 95), detail: s["inferences_hz"].map { "\(Fmt.number($0)) inferences/s" }),
                Tile(label: "\(s.accelerator) temperature", value: Fmt.number(s["tpu_temp"], 1, " °C"), level: Level(s["tpu_temp"], warn: 75, bad: 85)),
                Tile(label: "\(s.accelerator) memory", value: amount(s, "tpu_mem_used", "tpu_mem_total") ?? "–", detail: modelMemory(s)),
            ]),
            ("Storage", [
                Tile(label: "SD card", value: Fmt.number(s["disk_sd"], 0, " %"), level: Level(s["disk_sd"], warn: 80, bad: 95), detail: disk(s, "sd")),
                Tile(label: "NVMe", value: s["disk_nvme"].map { Fmt.number($0, 0, " %") } ?? "not mounted", level: s["disk_nvme"] == nil ? .warn : Level(s["disk_nvme"], warn: 80, bad: 95), detail: disk(s, "nvme")),
                Tile(label: "NVMe temperature", value: Fmt.number(s["nvme_temp"], 1, " °C"), level: Level(s["nvme_temp"], warn: 65, bad: 75)),
            ]),
            ("Network and audio", [
                Tile(label: "Wi-Fi", value: Fmt.number(s["wifi_dbm"], 0, " dBm"), level: Level(s["wifi_dbm"], warn: -70, bad: -80, lowIsBad: true)),
                Tile(label: "Traffic", value: "↓ \(rate(s["net_rx"])) ↑ \(rate(s["net_tx"]))"),
                microphone(s),
            ]),
        ]
    }

    /// What each vision model takes; the rest is the language model and the card's own system.
    private static func modelMemory(_ s: MetricsHistory.Sample) -> String? {
        guard let used = s["tpu_mem_used"], !s.models.isEmpty else { return nil }
        let rest = max(0, used - s.models.reduce(0) { $0 + $1.bytes })
        return (s.models.map { "\($0.name) \(Fmt.size($0.bytes))" } + ["language model and system \(Fmt.size(rest))"]).joined(separator: " · ")
    }

    /// Driven but 0 rpm means a stuck or unplugged fan.
    private static func fan(_ s: MetricsHistory.Sample) -> Tile {
        let percent = s["fan_pct"], rpm = s["fan_rpm"]
        guard percent != nil || rpm != nil else { return Tile(label: "Fan", value: "–") }
        let stalled = (percent ?? 0) > 0 && rpm == 0
        return Tile(label: "Fan", value: percent.map { $0 == 0 ? "off" : Fmt.number($0, 0, " %") } ?? Fmt.number(rpm, 0, " rpm"), level: stalled ? .warn : .ok,
                    detail: stalled ? "0 rpm: fan not turning?" : percent == nil ? nil : rpm.map { Fmt.number($0, 0, " rpm") })
    }

    private static func microphone(_ s: MetricsHistory.Sample) -> Tile {
        if s.flag("mic_stalled") { return Tile(label: "Microphone", value: "no audio", level: .bad, detail: "speech sensor online, but the microphone delivers nothing") }
        guard let level = s["mic_db"] else { return Tile(label: "Microphone", value: "offline", level: .warn) }
        let parts = [s["mic_peak_db"].map { "peak \(Fmt.number($0))" }, s["mic_noise_db"].map { "noise \(Fmt.number($0))" },
                     s["mic_threshold_db"].map { "speech above \(Fmt.number($0)) dBFS" }]
        return Tile(label: "Microphone", value: Fmt.number(level, 0, " dBFS"), level: .ok, detail: parts.compactMap { $0 }.joined(separator: " · "))
    }

    /// "6.2 of 58 GB"
    static func amount(_ s: MetricsHistory.Sample, _ used: String, _ total: String) -> String? {
        guard let u = s[used], let t = s[total] else { return nil }
        return "\(gb(u)) of \(gb(t)) GB"
    }
    private static func gb(_ v: Double) -> String { let g = v / 1_073_741_824; return Fmt.number(g, g >= 100 ? 0 : 1) }
    private static func disk(_ s: MetricsHistory.Sample, _ name: String) -> String? {
        amount(s, "disk_\(name)_used", "disk_\(name)_total").map { $0 + (s["disk_\(name)_free"].map { " · \(gb($0)) GB free" } ?? "") }
    }
}

/// One chart per measure (one unit, one y-axis), in the tiles' order.
struct ChartSpec: Identifiable {
    struct Series { let label: String; let key: String; var used: String?; var total: String? }
    let title: String
    let unit: String
    let series: [Series]
    var min: Double?
    var max: Double?
    var digits = 0
    var scale = 1.0
    var pad = 1.0
    var atLeast: Double?          // the axis reaches this far even when values are small
    var id: String { title }

    /// Series colours of the web charts (app.css --series-1…4, dark).
    static let colors = [Color(hex: 0x338CED), Color(hex: 0xE76624), Color(hex: 0x00A888), Color(hex: 0xA07CE6)]

    static let all: [ChartSpec] = [
        ChartSpec(title: "CPU usage", unit: "%", series: [Series(label: "CPU", key: "cpu")], min: 0, max: 100),
        // one busy core hides in the average
        ChartSpec(title: "CPU per core", unit: "%", series: (0..<4).map { Series(label: "core \($0)", key: "cpu_core\($0)") }, min: 0, max: 100),
        ChartSpec(title: "Temperature", unit: "°C", series: [Series(label: "CPU", key: "cpu_temp"), Series(label: "accelerator", key: "tpu_temp"), Series(label: "NVMe", key: "nvme_temp")], min: 30, digits: 1),
        ChartSpec(title: "Memory used", unit: "%", series: [Series(label: "RAM", key: "mem", used: "mem_used", total: "mem_total")], min: 0, max: 100),
        ChartSpec(title: "Battery", unit: " V", series: [Series(label: "battery", key: "battery_v")], digits: 2, pad: 0.1),
        ChartSpec(title: "Battery current", unit: " A", series: [Series(label: "mean", key: "battery_a"), Series(label: "peak", key: "battery_a_max")], digits: 2, pad: 0.1),
        ChartSpec(title: "I2C timeouts", unit: "", series: [Series(label: "timeouts", key: "i2c_errors")], min: 0, atLeast: 5),
        ChartSpec(title: "Vision inference", unit: " ms", series: [Series(label: "inference", key: "inference_ms")], min: 0, digits: 1),
        ChartSpec(title: "Accelerator busy", unit: "%", series: [Series(label: "busy", key: "tpu_busy")], min: 0, max: 100),
        ChartSpec(title: "Disk used", unit: "%", series: [Series(label: "SD", key: "disk_sd", used: "disk_sd_used", total: "disk_sd_total"), Series(label: "NVMe", key: "disk_nvme", used: "disk_nvme_used", total: "disk_nvme_total")], min: 0, max: 100),
        ChartSpec(title: "Network", unit: " KB/s", series: [Series(label: "down", key: "net_rx"), Series(label: "up", key: "net_tx")], min: 0, scale: 1 / 1024),
        ChartSpec(title: "Wi-Fi signal", unit: " dBm", series: [Series(label: "signal", key: "wifi_dbm")], pad: 3),
        ChartSpec(title: "Microphone level", unit: " dBFS", series: [Series(label: "level", key: "mic_db"), Series(label: "peak", key: "mic_peak_db"), Series(label: "speech threshold", key: "mic_threshold_db")], min: -90, max: 0),
    ]

    func range(_ values: [Double]) -> (Double, Double) {
        var lo = Swift.min(values.min() ?? 0, self.min ?? .infinity), hi = Swift.max(values.max() ?? 1, self.max ?? -.infinity, atLeast ?? -.infinity)
        if hi - lo < 1e-9 { lo -= pad; hi += pad }
        if self.min == nil { lo -= (hi - lo) * 0.1 }
        if self.max == nil { hi += (hi - lo) * 0.1 }
        return (lo, hi)
    }
}

struct MetricChart: View {
    let spec: ChartSpec
    let history: MetricsHistory
    let minutes: Double
    @State private var touch: CGFloat?

    private static let left = 40.0, right = 6.0, top = 6.0, bottom = 18.0

    var body: some View {
        let now = history.samples.last?.time ?? 0, start = now - minutes * 60
        let samples = history.samples.filter { $0.time >= start }
        VStack(alignment: .leading, spacing: 6) {
            Text(spec.title).font(.system(size: 13, weight: .semibold)).foregroundStyle(Theme.text)
            GeometryReader { geo in
                let width = geo.size.width - Self.left - Self.right
                let picked = touch.flatMap { x in
                    let t = start + Double((x - Self.left) / width) * (now - start)
                    return samples.min { abs($0.time - t) < abs($1.time - t) }
                }
                VStack(alignment: .leading, spacing: 6) {
                    legend(picked ?? samples.last, picked: picked != nil).frame(height: 32, alignment: .topLeading)
                    Canvas { context, size in draw(context, size, samples, start, now, picked) }
                        .contentShape(Rectangle())
                        // taps only: a drag gesture here would keep the page from scrolling
                        .gesture(SpatialTapGesture().onEnded { tap in
                            if let old = touch, abs(old - tap.location.x) < 14 { touch = nil } else { touch = tap.location.x }
                        })
                }
            }
            .frame(height: 168)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("\(spec.title): " + spec.series.map { "\($0.label) \(value($0, samples.last))" }.joined(separator: ", "))
    }

    private func value(_ series: ChartSpec.Series, _ sample: MetricsHistory.Sample?) -> String {
        Fmt.number(sample?[series.key].map { $0 * spec.scale }, spec.digits, spec.unit)
    }

    private func legend(_ sample: MetricsHistory.Sample?, picked: Bool) -> some View {
        FlowLayout(spacing: 8) {
            if picked, let sample {
                Text(Fmt.time(Date(timeIntervalSince1970: sample.time)) + (sample.flag("under_voltage") ? " under-voltage" : ""))
                    .font(.system(size: 11, weight: .semibold, design: .monospaced)).foregroundStyle(Theme.text)
            }
            ForEach(spec.series.indices, id: \.self) { i in
                let series = spec.series[i]
                let amount = sample.flatMap { s in series.used.flatMap { used in series.total.flatMap { MetricTiles.amount(s, used, $0) } } }
                HStack(spacing: 4) {
                    if spec.series.count > 1 { RoundedRectangle(cornerRadius: 2).fill(ChartSpec.colors[i]).frame(width: 9, height: 9) }
                    Text((spec.series.count > 1 ? "\(series.label) " : "") + value(series, sample) + (amount.map { " (\($0))" } ?? ""))
                        .font(.system(size: 11, design: .monospaced)).foregroundStyle(Theme.muted)
                }
            }
        }
    }

    private func draw(_ context: GraphicsContext, _ size: CGSize, _ samples: [MetricsHistory.Sample], _ start: Double, _ now: Double,
                      _ picked: MetricsHistory.Sample?) {
        let w = size.width - Self.left - Self.right, h = size.height - Self.top - Self.bottom
        func label(_ text: String, _ x: Double, _ y: Double, _ anchor: UnitPoint) {
            context.draw(Text(text).font(.system(size: 10, design: .monospaced)).foregroundColor(Theme.muted), at: CGPoint(x: x, y: y), anchor: anchor)
        }
        let values = samples.flatMap { s in spec.series.compactMap { s[$0.key].map { $0 * spec.scale } } }
        guard !values.isEmpty, now > start else { label("no data", Self.left + w / 2, Self.top + h / 2, .center); return }
        let (lo, hi) = spec.range(values)
        func x(_ t: Double) -> Double { Self.left + (t - start) / (now - start) * w }
        func y(_ v: Double) -> Double { Self.top + h - (v - lo) / (hi - lo) * h }

        for s in samples where s.flag("under_voltage") {
            let x0 = max(Self.left, x(s.time - history.period / 2)), x1 = min(Self.left + w, x(s.time + history.period / 2))
            if x1 > x0 { context.fill(Path(CGRect(x: x0, y: Self.top, width: x1 - x0, height: h)), with: .color(Theme.bad.opacity(0.18))) }
        }
        for k in 0...2 {
            let v = lo + (hi - lo) * Double(k) / 2
            context.stroke(Path { $0.move(to: CGPoint(x: Self.left, y: y(v))); $0.addLine(to: CGPoint(x: Self.left + w, y: y(v))) }, with: .color(Theme.border))
            label(Fmt.number(v, hi - lo < 3 ? max(1, spec.digits) : 0), Self.left - 5, y(v), .trailing)
        }
        label("-\(Int(minutes)) min", Self.left, size.height, .bottomLeading)
        label("-\((minutes / 2).formatted()) min", Self.left + w / 2, size.height, .bottom)
        label("now", Self.left + w, size.height, .bottomTrailing)
        for (i, series) in spec.series.enumerated() {
            var path = Path(), pen = false                      // broken where values are missing
            for s in samples {
                guard let v = s[series.key] else { pen = false; continue }
                let p = CGPoint(x: x(s.time), y: y(v * spec.scale))
                if pen { path.addLine(to: p) } else { path.move(to: p) }
                pen = true
            }
            context.stroke(path, with: .color(ChartSpec.colors[i]), style: StrokeStyle(lineWidth: 2, lineJoin: .round))
        }
        if let picked {
            let px = x(picked.time)
            context.stroke(Path { $0.move(to: CGPoint(x: px, y: Self.top)); $0.addLine(to: CGPoint(x: px, y: Self.top + h)) }, with: .color(Theme.muted.opacity(0.6)))
            for (i, series) in spec.series.enumerated() {
                guard let v = picked[series.key] else { continue }
                context.fill(Path(ellipseIn: CGRect(x: px - 4, y: y(v * spec.scale) - 4, width: 8, height: 8)), with: .color(ChartSpec.colors[i]))
            }
        }
    }
}

/// The IMU's magnetometer, for diagnosis only: nothing steers by it.
struct CompassPanel: View {
    @Environment(LiveData.self) private var live

    var body: some View {
        let compass = live.compass
        if let last = compass.samples.last {
            let verdict = compass.verdict
            Panel {
                PanelHeader("Compass") {
                    if let v = verdict {
                        Tag("\(v.level == .ok ? "steady" : v.level == .warn ? "disturbed" : "unusable") · north wanders \(Fmt.number(v.spread))°", color: v.level.color)
                    } else { Tag("measuring…") }
                }
                rose(last, verdict).frame(width: 200, height: 200).frame(maxWidth: .infinity)
                TileGrid(tiles: tiles(last, verdict))
                chart(compass.samples, verdict).frame(height: 200)
                Note("Undisturbed, north stays put while the crawler turns (amber line flat) and the field matches the earth's (in Germany about 49 µT, dip 66°). Servos, their currents, the battery and steel nearby bend it: watch both lines while it walks. Calibration 0–3 is the chip's own estimate; turn it slowly around all axes once to raise it.")
            }
        }
    }

    private func tiles(_ s: Compass.Sample, _ v: Compass.Verdict?) -> [Tile] {
        func grade(_ off: Double, _ good: Double, _ fair: Double) -> Level { off <= good ? .ok : off <= fair ? .warn : .bad }
        return [
            Tile(label: "Heading", value: Fmt.number(s.heading, 0, "°"), detail: "clockwise from magnetic north"),
            Tile(label: "North wanders", value: v.map { Fmt.number($0.spread, 0, "°") } ?? "–", level: v.map { grade($0.spread, 5, 15) } ?? .neutral,
                 detail: "max − min over 30 s; undisturbed a few degrees"),
            Tile(label: "Field", value: Fmt.number(s.field, 1, " µT"), level: grade(abs(s.field - Compass.earthUT), 5, 10),
                 detail: (v.map { "\(Fmt.number($0.fieldMin))–\(Fmt.number($0.fieldMax)) µT over 30 s; " } ?? "") + "earth ≈ 49"),
            Tile(label: "Dip", value: Fmt.number(s.dip, 0, "°"), level: grade(abs(s.dip - Compass.earthDip), 5, 12), detail: "below horizontal; earth ≈ 66°"),
            Tile(label: "Calibration", value: s.accuracy.map { "\($0) / 3" } ?? "–", level: s.accuracy.map { $0 >= 2 ? .ok : $0 == 1 ? .warn : .bad } ?? .neutral,
                 detail: "the chip's own estimate"),
        ]
    }

    /// Two needles: the compass (amber) and where north should be by the gyro alone (grey).
    private func rose(_ s: Compass.Sample, _ v: Compass.Verdict?) -> some View {
        Canvas { context, size in
            let mid = CGPoint(x: size.width / 2, y: size.height / 2), r = size.width / 2 - 14
            context.stroke(Path(ellipseIn: CGRect(x: mid.x - r, y: mid.y - r, width: 2 * r, height: 2 * r)), with: .color(Theme.border), lineWidth: 2)
            context.draw(Text("ahead").font(.system(size: 10, design: .monospaced)).foregroundColor(Theme.muted), at: CGPoint(x: mid.x, y: 6))
            func needle(_ deg: Double, _ color: Color, _ width: Double, _ length: Double) {
                let a = deg * .pi / 180
                func at(_ d: Double) -> CGPoint { CGPoint(x: mid.x + sin(a) * d, y: mid.y - cos(a) * d) }
                context.stroke(Path { $0.move(to: mid); $0.addLine(to: at(r * length)) }, with: .color(color), style: StrokeStyle(lineWidth: width, lineCap: .round))
                context.draw(Text("N").font(.system(size: 11, weight: .bold, design: .monospaced)).foregroundColor(color), at: at(r * length + 9))
            }
            if let v { needle(s.yaw - v.reference, Theme.muted, 2, 0.75) }
            needle(-s.heading, Theme.accent, 4, 0.85)
            context.fill(Path(ellipseIn: CGRect(x: mid.x - 5, y: mid.y - 5, width: 10, height: 10)), with: .color(Theme.text))
        }
        .accessibilityLabel("Compass needle")
    }

    private func chart(_ samples: [Compass.Sample], _ v: Compass.Verdict?) -> some View {
        Canvas { context, size in
            guard let last = samples.last else { return }
            let left = 54.0, right = size.width - 6, half = (size.height - 34) / 2
            let reference = v?.reference ?? last.north
            let off = samples.map { Compass.wrap180($0.north - reference) }
            let span = max(20, off.map(abs).max() ?? 0)
            let fields = samples.map(\.field)
            func text(_ s: String, _ x: Double, _ y: Double, _ anchor: UnitPoint) {
                context.draw(Text(s).font(.system(size: 10, design: .monospaced)).foregroundColor(Theme.muted), at: CGPoint(x: x, y: y), anchor: anchor)
            }
            func plot(_ top: Double, _ name: String, _ unit: String, _ lo: Double, _ hi: Double, _ zero: Double, _ values: [Double], _ color: Color) {
                func y(_ value: Double) -> Double { top + half - (value - lo) / (hi - lo) * half }
                context.stroke(Path(CGRect(x: left, y: top, width: right - left, height: half)), with: .color(Theme.border))
                context.stroke(Path { $0.move(to: CGPoint(x: left, y: y(zero))); $0.addLine(to: CGPoint(x: right, y: y(zero))) }, with: .color(Theme.muted.opacity(0.4)), style: StrokeStyle(dash: [4, 4]))
                text(name, left - 6, top + half / 2, .trailing)
                text(Fmt.number(hi, 0, unit), left - 6, top, .topTrailing)
                text(Fmt.number(lo, 0, unit), left - 6, top + half, .bottomTrailing)
                var path = Path()
                path.addLines(zip(samples, values).map { CGPoint(x: left + (1 - (last.time - $0.time) / Compass.keepS) * (right - left), y: y($1)) })
                context.stroke(path, with: .color(color), lineWidth: 2)
            }
            plot(4, "north", "°", -span, span, 0, off, Theme.accent)
            plot(16 + half, "field", " µT", min(39, fields.min() ?? 39) - 2, max(59, fields.max() ?? 59) + 2, Compass.earthUT, fields, Theme.text)
            text("−60 s", left, size.height, .bottomLeading)
            text("now", right, size.height, .bottomTrailing)
        }
        .accessibilityLabel("Where north lies and field strength, last 60 seconds")
    }
}
