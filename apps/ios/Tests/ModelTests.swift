import XCTest
@testable import PiCrawler

final class ModelTests: XCTestCase {
    private func json(_ text: String) throws -> JSON { try JSON(data: Data(text.utf8)) }

    func testJSONToleratesMissingAndOddFields() throws {
        let j = try json(#"{"a": null, "n": 3, "list": [1, "x"], "o": {"status": "online"}}"#)
        XCTAssertFalse(j["a"].exists)
        XCTAssertNil(j["missing"]["deeper"][4].string)
        XCTAssertEqual(j["n"].double, 3)
        XCTAssertNil(j["list"][1].double)
        XCTAssertTrue(j["o"].online)
        XCTAssertEqual(try json("[{\"id\": 1}]").array.count, 1)          // events may be arrays ("history")
    }

    func testFrameParserCutsJPEGsAcrossChunks() {
        var parser = JPEGFrameParser()
        XCTAssertEqual(parser.feed([0x2D, 0x2D, 0xFF, 0xD8, 1, 2]).count, 0)
        XCTAssertEqual(parser.feed([3, 0xFF, 0xD9, 0x0D, 0xFF, 0xD8, 9, 0xFF, 0xD9]),
                       [Data([0xFF, 0xD8, 1, 2, 3, 0xFF, 0xD9]), Data([0xFF, 0xD8, 9, 0xFF, 0xD9])])
    }

    func testBoxColoursMatchTheBrowser() {
        // PC.boxColor in static/app.js: h = h * 31 + charCode, modulo the palette
        XCTAssertEqual(SceneOverlay.colorIndex("cat"), 98262 % 5)
        XCTAssertEqual(SceneOverlay.colorIndex(""), 0)
        XCTAssertEqual(SceneOverlay.colorIndex("dining table"), Int("dining table".utf16.reduce(UInt64(0)) { ($0 * 31 + UInt64($1)) % 4_294_967_296 } % 5))
    }

    func testRoomModelJoinsVoxelRunsAndExportsOBJ() throws {
        let room = try json("""
            {"grid": ["?#", ".."], "cell_cm": 5, "voxel_cm": 5,
             "voxels": [[0, 1, 0, 4], [0, 1, 1, 4], [0, 1, 3, 4]]}
            """)
        let model = try XCTUnwrap(RoomModel(room))
        XCTAssertEqual(model.floor.count, 3)
        XCTAssertEqual(model.boxes.filter { !$0.voxel }.map(\.z1), [20])
        XCTAssertEqual(model.boxes.filter(\.voxel).map { [$0.z0, $0.z1] }, [[0, 10], [15, 20]])
        let lines = model.obj.split(separator: "\n")
        XCTAssertEqual(lines.filter { $0.hasPrefix("v ") }.count, 3 * 4 + 3 * 8)
        XCTAssertEqual(lines.filter { $0.hasPrefix("f ") }.count, 3 + 3 * 6)
        XCTAssertFalse(lines.dropFirst().contains { $0.contains(",") })                              // decimal points in every region
        XCTAssertNil(RoomModel(try json("{}")))
    }

    func testMapShowsTheScanThenTheLiveMapThenTheNewest() throws {
        let scanning = LocalMap(try json(#"{"status": "scanning", "ts": 10}"#)), scan = LocalMap(try json(#"{"status": "done", "ts": 10}"#))
        let room = LocalMap(try json(#"{"status": "room", "ts": 20}"#))
        XCTAssertEqual(MapSource.automatic(live: true, scan: scanning, room: room, scanJustEnded: false), .scan)
        XCTAssertEqual(MapSource.automatic(live: true, scan: scan, room: room, scanJustEnded: true), .scan)
        XCTAssertEqual(MapSource.automatic(live: true, scan: scan, room: room, scanJustEnded: false), .live)
        XCTAssertEqual(MapSource.automatic(live: false, scan: scan, room: room, scanJustEnded: false), .room)
        XCTAssertNil(MapSource.automatic(live: false, scan: nil, room: nil, scanJustEnded: false))
    }

    func testTrackReturnsFreshEntriesOnly() {
        let track = Track(entries: [(1.0, "a"), (2.0, "b")])
        XCTAssertNil(track.at(0.5))
        XCTAssertEqual(track.at(1.5, ttl: 0.6), "a")
        XCTAssertNil(track.at(3, ttl: 0.6))
        XCTAssertEqual(track.at(3), "b")
    }

    func testCompassVerdict() throws {
        var compass = Compass()
        for i in 0...100 {
            // north swings across 180 degrees: the mean must not fall for the jump
            let north = i % 2 == 0 ? 179.0 : -179.0
            compass.add(try json("{\"yaw\": 0, \"mag\": {\"north_deg\": \(north), \"field_ut\": 49, \"dip_deg\": 66, \"heading_deg\": 10}}"), now: Double(i) / 5)
        }
        let verdict = try XCTUnwrap(compass.verdict)
        XCTAssertEqual(verdict.spread, 2, accuracy: 0.01)
        XCTAssertEqual(verdict.level, .ok)
    }

    func testMetricsMergeKeepsLiveSamples() throws {
        var history = MetricsHistory()
        history.add(try json(#"{"ts": 100, "cpu": 5, "under_voltage": true, "tpu_temp": null}"#))
        history.merge(try json(#"{"period_s": 2, "samples": [{"ts": 90, "cpu": 1}, {"ts": 95, "cpu": 2}]}"#))
        XCTAssertEqual(history.samples.map(\.time), [90, 95, 100])
        XCTAssertTrue(history.samples[2].flag("under_voltage"))
        XCTAssertNil(history.samples[2]["tpu_temp"])
        XCTAssertEqual(history.period, 2)
    }

    func testManualAddress() {
        XCTAssertEqual(Robot.manual("10.0.0.5").port, 443)
        XCTAssertEqual(Robot.manual("robot.local:8080").baseURL.absoluteString, "https://robot.local:8080")
        XCTAssertEqual(Robot.manual("fe80::1").host, "fe80::1")
    }

    func testUtteranceNormalization() {
        XCTAssertEqual(Utterance.norm(" Roboter,  steh AUF! "), "roboter steh auf")
    }
}
