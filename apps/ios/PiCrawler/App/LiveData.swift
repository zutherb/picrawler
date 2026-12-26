import Foundation
import Observation

/// Everything the robot sends while connected (the web service's /events). Observable per
/// property, so ten detections a second redraw the video overlay and nothing else.
@MainActor
@Observable
final class LiveData {
    var linkUp = false
    var frame: Data?
    var videoError: String?

    /// Service states, distance, battery, agent … (LiveState.snapshot in services/web/state.py)
    private(set) var status = JSON(nil)
    private(set) var detections: [Detection] = []
    private(set) var detectionsAt = Date.distantPast
    private(set) var pose = Pose(JSON(nil))
    private(set) var poseAt = Date.distantPast
    private(set) var gesture = ""
    private(set) var gestureAt = Date.distantPast
    private(set) var localMap: LocalMap?       // last look-around scan
    private(set) var scan = JSON(nil)
    private(set) var worldMap: LocalMap?       // live map while the crawler moves
    private(set) var world = JSON(nil)
    private(set) var room = JSON(nil)
    private(set) var roomMap: LocalMap?        // the explored room
    private(set) var rooms = JSON(nil)         // named rooms
    private(set) var depth: DepthGrid?
    private(set) var depthAt = Date.distantPast
    private(set) var recent: [LogRow] = []     // newest first
    private(set) var lastLog: LogRow?
    private(set) var replies: [AgentReply] = []
    private(set) var recording = RecordingState(JSON(nil))
    private(set) var oled: OledFrame?
    private(set) var gamepad = JSON(nil)
    private(set) var lastButton: String?
    private(set) var compass = Compass()
    private(set) var metrics = MetricsHistory()
    private(set) var bluetooth: (id: Int, message: JSON) = (0, JSON(nil))

    /// The live map is only shown while the mapper maps.
    var mapping: Bool { worldMap?.status == "mapping" }
    var battery: JSON? { status["battery"]["present"].bool == true ? status["battery"] : nil }
    var distanceCM: Double? { status["distance_cm"].double }
    var motion: String {
        let motion = status["motion"], state = motion["status"].string ?? "unknown"
        return state == "running" ? "running \(motion["name"].string ?? "")" : state
    }

    func apply(_ event: String, _ data: JSON) {
        switch event {
        case "status": status = data
        case "detections":
            detections = data["objects"].array.compactMap(Detection.init)
            detectionsAt = Date()
        case "pose":
            pose = Pose(data["keypoints"])
            poseAt = Date()
        case "gesture":
            gesture = gestureText(data)
            gestureAt = Date()
        case "map":
            scan = data
            localMap = LocalMap(data)
        case "world":
            world = data
            worldMap = LocalMap(data)
        case "room":
            room = data
            roomMap = LocalMap(data)
        case "rooms": rooms = data
        case "depth":
            depth = DepthGrid(data)
            depthAt = Date()
        case "history": recent = data.array.compactMap(LogRow.init).reversed()
        case "log":
            guard let row = LogRow(data) else { return }
            lastLog = row
            if let index = recent.firstIndex(where: { $0.id == row.id }) { recent[index] = row }
            else { recent = Array(([row] + recent).prefix(30)) }
        case "agent": replies = Array(([AgentReply(data)] + replies).prefix(20))
        case "recording": recording = RecordingState(data)
        case "display": if let frame = OledFrame(data) { oled = frame }
        case "gamepad":
            gamepad = data
            if let button = data["buttons"].strings.last { lastButton = button }
        case "imu": compass.add(data)
        case "metrics": metrics.add(data)
        case "bluetooth": bluetooth = (bluetooth.id + 1, data)
        default: break
        }
    }

    func loadMetrics(_ json: JSON) { metrics.merge(json) }
}
