import Foundation

/// Samples of the System page: the service keeps an hour, new ones arrive every few seconds.
struct MetricsHistory {
    /// One sample: numbers by key (booleans as 0/1), services/web/metrics.py.
    struct Sample {
        let time: Double
        let values: [String: Double]
        let accelerator: String       // "Hailo-10H", "Coral"; "TPU" when unknown
        let models: [(name: String, bytes: Double)]      // memory of each model on the accelerator
        subscript(key: String) -> Double? { values[key] }
        func flag(_ key: String) -> Bool { (values[key] ?? 0) != 0 }

        init?(_ json: JSON) {
            guard let time = json["ts"].double else { return nil }
            self.time = time
            accelerator = json["accelerator"].string ?? "TPU"
            models = json["tpu_models"].array.compactMap { m in
                guard let name = m["name"].string, let bytes = m["bytes"].double else { return nil }
                return (name.replacingOccurrences(of: ".hef", with: ""), bytes)
            }
            values = ((json.raw as? [String: Any]) ?? [:]).compactMapValues { ($0 as? NSNumber)?.doubleValue }
        }
    }

    private(set) var samples: [Sample] = []
    private(set) var period = 5.0

    mutating func add(_ json: JSON) {
        guard let sample = Sample(json), sample.time > samples.last?.time ?? 0 else { return }
        samples.append(sample)
        let cutoff = sample.time - 3600
        if let first = samples.first, first.time < cutoff { samples.removeAll { $0.time < cutoff } }
    }

    /// The loaded history plus what arrived live after it.
    mutating func merge(_ json: JSON) {
        let loaded = json["samples"].array.compactMap(Sample.init)
        let newest = loaded.last?.time ?? 0
        samples = loaded + samples.filter { $0.time > newest }
        period = json["period_s"].double ?? period
    }
}

/// How far the IMU's magnetometer can be trusted (sensor/imu/attitude "mag"), as static/compass.js
/// judges it: undisturbed, north stays put in the gyro frame while the crawler turns.
struct Compass {
    static let keepS = 60.0, judgeS = 30.0, earthUT = 49.0, earthDip = 66.0

    struct Sample {
        let time: Double
        let north, field, dip, heading, yaw: Double
        let accuracy: Int?
    }
    struct Verdict {
        let reference: Double          // north in the gyro frame
        let spread: Double
        let fieldOff: Double
        let fieldMin, fieldMax: Double
        var level: Level {
            if spread <= 5 && fieldOff <= 5 { return .ok }
            return spread <= 15 && fieldOff <= 10 ? .warn : .bad
        }
    }

    private(set) var samples: [Sample] = []

    mutating func add(_ json: JSON, now: Double = ProcessInfo.processInfo.systemUptime) {
        let mag = json["mag"]
        guard let north = mag["north_deg"].double, let field = mag["field_ut"].double else { return }
        samples.append(Sample(time: now, north: north, field: field, dip: mag["dip_deg"].double ?? 0,
                              heading: mag["heading_deg"].double ?? 0, yaw: json["yaw"].double ?? 0,
                              accuracy: mag["accuracy"].int))
        if let first = samples.first, now - first.time > Self.keepS {
            samples.removeAll { now - $0.time > Self.keepS }
        }
    }

    /// nil until five seconds are there to compare.
    var verdict: Verdict? {
        guard let last = samples.last else { return nil }
        let recent = samples.filter { last.time - $0.time <= Self.judgeS }
        guard let first = recent.first, last.time - first.time >= 5 else { return nil }
        let x = recent.reduce(0) { $0 + cos($1.north * .pi / 180) }
        let y = recent.reduce(0) { $0 + sin($1.north * .pi / 180) }
        let reference = atan2(y, x) * 180 / .pi
        let off = recent.map { Self.wrap180($0.north - reference) }
        let fields = recent.map(\.field)
        return Verdict(reference: reference, spread: (off.max() ?? 0) - (off.min() ?? 0),
                       fieldOff: fields.map { abs($0 - Self.earthUT) }.max() ?? 0,
                       fieldMin: fields.min() ?? 0, fieldMax: fields.max() ?? 0)
    }

    static func wrap180(_ deg: Double) -> Double {
        let d = (deg + 180).truncatingRemainder(dividingBy: 360)
        return (d < 0 ? d + 360 : d) - 180
    }
}
