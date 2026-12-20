import Foundation

/// Loose access to the service's JSON: a missing or odd field is nil, never an error,
/// so an older or newer robot only loses the detail that changed.
struct JSON {
    let raw: Any?

    init(_ raw: Any?) { self.raw = raw is NSNull ? nil : raw }

    init(data: Data) throws {
        self.init(try JSONSerialization.jsonObject(with: data, options: .fragmentsAllowed))
    }

    subscript(key: String) -> JSON { JSON((raw as? [String: Any])?[key]) }
    subscript(index: Int) -> JSON {
        guard let list = raw as? [Any], list.indices.contains(index) else { return JSON(nil) }
        return JSON(list[index])
    }

    var exists: Bool { raw != nil }
    var string: String? { raw as? String }
    var double: Double? { (raw as? NSNumber)?.doubleValue }
    var int: Int? { double.flatMap { $0.isFinite && abs($0) < 1e15 ? Int($0.rounded()) : nil } }
    var bool: Bool? { (raw as? NSNumber)?.boolValue }
    var array: [JSON] { (raw as? [Any])?.map(JSON.init) ?? [] }
    var keys: [String] { (raw as? [String: Any])?.keys.sorted() ?? [] }
    var strings: [String] { array.compactMap(\.string) }
    var date: Date? { double.map(Date.init(timeIntervalSince1970:)) }
    var online: Bool { self["status"].string == "online" }
}
