import Foundation

// What the web service sends, parsed once. Field names: services/web/state.py and the publishing services.

/// One recognized object (sensor/vision/detections), box normalized to the image.
struct Detection {
    let label: String
    let score: Double
    let box: [Double]          // x0, y0, x1, y1
    let floorCM: Double?

    init?(_ json: JSON) {
        let box = json["box"].array.compactMap(\.double)
        guard let label = json["label"].string, box.count == 4 else { return nil }
        self.label = label
        self.box = box
        score = json["score"].double ?? 0
        floorCM = json["floor_cm"].double
    }

    var caption: String {
        String(format: "%@ %.2f", label, score) + (floorCM.map { " · \(Int($0.rounded())) cm" } ?? "")
    }
}

/// 17 body keypoints (sensor/vision/pose): x, y normalized, and a score.
struct Pose {
    struct Point { let x: Double; let y: Double; let score: Double }
    let points: [Point]

    init(_ keypoints: JSON) {
        points = keypoints.array.map { Point(x: $0[0].double ?? 0, y: $0[1].double ?? 0, score: $0[2].double ?? 0) }
    }
}

/// "wave → wave" or "wave (no action)".
func gestureText(_ json: JSON) -> String {
    let gesture = json["gesture"].string ?? "?"
    if let action = json["action"].string { return "\(gesture) → \(action)" }
    return "\(gesture) (\(json["reason"].string ?? "no action"))"
}

/// Distances from the camera (sensor/vision/depth) as rows x columns, like a ToF sensor.
struct DepthGrid {
    let ok: Bool
    let cm: [[Double?]]
    let obstacle: [[Bool]]
    let drop: [[Bool]]         // the floor ends here
    let maxCM: Double
    let caption: String

    init(_ json: JSON) {
        ok = json["status"].string == "ok"
        cm = json["cm"].array.map { $0.array.map(\.double) }
        obstacle = json["obstacle"].array.map { $0.array.map { $0.bool ?? false } }
        drop = json["drop"].array.map { $0.array.map { $0.double != nil } }
        maxCM = json["max_cm"].double ?? 150
        if ok {
            var parts = ["\(Fmt.number(json["ms"].double)) ms", "fit \(Fmt.number((json["fit_rms"].double).map { $0 * 100 })) %"]
            if json["echo_anchor"].bool == true { parts.append("echo") }
            if let edge = json["drop_cm"].double { parts.append("edge \(Fmt.number(edge)) cm") }
            caption = parts.joined(separator: " · ")
        } else {
            caption = "no floor in view"
        }
    }
}

/// A row of the object log: something seen for a while, or an event.
struct LogRow: Identifiable {
    let id: String
    let dbID: Int?
    let event: Bool
    let label: String
    let start: Date
    let end: Date?
    let score: Double?
    let count: Int
    let detail: String

    init?(_ json: JSON) {
        guard let label = json["label"].string, let start = json["start"].date else { return nil }
        self.label = label
        self.start = start
        dbID = json["id"].int
        id = dbID.map(String.init) ?? "\(label)-\(start.timeIntervalSince1970)"
        event = json["kind"].string != "sighting"
        end = json["end"].date
        score = json["max_score"].double
        count = json["max_count"].int ?? 0
        detail = json["detail"].string ?? json["mode"].string ?? ""
    }

    /// "14:02:10 – 14:02:31 · 2× · 0.91" or "14:03:00 · obstacle"
    var summary: String {
        if event { return [Fmt.when(start), detail].filter { !$0.isEmpty }.joined(separator: " · ") }
        var text = "\(Fmt.when(start)) – \(end.map(Fmt.time) ?? "now")"
        if count > 1 { text += " · \(count)×" }
        if let score { text += String(format: " · %.2f", score) }
        return text
    }
}

struct AgentReply: Identifiable {
    let id = UUID()
    let request: String
    let text: String
    let meta: String
    let time: Date

    init(_ json: JSON) {
        request = json["request"].string ?? ""
        text = json["text"].string ?? ""
        time = json["ts"].date ?? Date()
        meta = [json["source"].string, json["brain"].string, json["seconds"].double.map { "\($0.formatted()) s" }]
            .compactMap { $0 }.joined(separator: " · ")
    }
}

/// The recorder's state; everyone sees that it runs.
struct RecordingState {
    let active: Bool
    let elapsed: Double
    let size: Double?
    let user: String
    let last: JSON

    init(_ json: JSON) {
        active = json["active"].bool ?? false
        elapsed = json["elapsed_s"].double ?? 0
        size = json["size"].double
        user = json["user"].string ?? "?"
        last = json["last"]
    }
}

/// A picture of the robot's OLED: 1 bit per pixel, 8 per byte, MSB = leftmost.
struct OledFrame {
    let width: Int
    let height: Int
    let bytes: [UInt8]
    let time: Date?

    init?(_ json: JSON) {
        guard let w = json["w"].int, let h = json["h"].int, (1...512).contains(w), (1...512).contains(h),
              let data = json["data"].string.flatMap({ Data(base64Encoded: $0) }),
              data.count >= (w + 7) / 8 * h else { return nil }
        width = w
        height = h
        bytes = [UInt8](data)
        time = json["ts"].date
    }

    func lit(_ x: Int, _ y: Int) -> Bool { bytes[y * ((width + 7) / 8) + x / 8] & (0x80 >> UInt8(x % 8)) != 0 }
}

/// Numbers and times as the web UI writes them.
enum Fmt {
    static func number(_ value: Double?, _ digits: Int = 0, _ unit: String = "") -> String {
        guard let value, value.isFinite else { return "–" }
        return String(format: "%.\(digits)f", value) + unit
    }
    static func size(_ bytes: Double?) -> String {
        guard let bytes else { return "–" }
        return bytes >= 1_073_741_824 ? number(bytes / 1_073_741_824, 1, " GB") : number(max(0, bytes / 1_048_576), 0, " MB")
    }
    static func duration(_ seconds: Double?) -> String {
        let s = max(0, Int((seconds ?? 0).rounded()))
        return String(format: "%d:%02d", s / 60, s % 60)
    }
    static func time(_ date: Date) -> String { date.formatted(date: .omitted, time: .standard) }
    static func dateTime(_ date: Date) -> String { date.formatted(date: .numeric, time: .standard) }
    /// Today only the time, older entries with the date.
    static func when(_ date: Date) -> String { Calendar.current.isDateInToday(date) ? time(date) : dateTime(date) }
}
