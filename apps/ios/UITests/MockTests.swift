import XCTest

/// Uses the app against the web service's fake mode (README.md, "Testing"). Skipped without
/// TEST_RUNNER_PICRAWLER_HOST, so it never talks to a real robot by accident.
final class MockTests: XCTestCase {
    private var app: XCUIApplication!

    override func setUpWithError() throws {
        continueAfterFailure = false
        app = XCUIApplication()
    }

    private func launch(_ page: String, user: String = "admin") throws {
        let env = ProcessInfo.processInfo.environment
        guard let host = env["PICRAWLER_HOST"], let password = env["PICRAWLER_PASSWORD"] else {
            throw XCTSkip("no mock given")
        }
        app.launchEnvironment = ["PICRAWLER_HOST": host, "PICRAWLER_AUTOLOGIN": "\(user):\(password)", "PICRAWLER_PAGE": page]
        app.launch()
        XCTAssertTrue(app.buttons["STOP"].firstMatch.waitForExistence(timeout: 20))
    }

    private func shot(_ name: String) {
        let screenshot = XCUIScreen.main.screenshot()
        if let folder = ProcessInfo.processInfo.environment["PICRAWLER_SHOTS"] {
            try? screenshot.pngRepresentation.write(to: URL(filePath: folder).appending(path: "\(name).png"))
        }
        let attachment = XCTAttachment(screenshot: screenshot)
        attachment.name = name
        add(attachment)
    }

    private func find(_ element: XCUIElement) {
        for _ in 0..<20 where !(element.exists && element.isHittable) { app.swipeUp(velocity: .slow) }
        for _ in 0..<20 where !(element.exists && element.isHittable) { app.swipeDown(velocity: .slow) }    // passed it
        XCTAssertTrue(element.isHittable, "\(element)")
    }

    func testLive() throws {
        try launch("live")
        XCTAssertTrue(app.staticTexts["STATUS"].waitForExistence(timeout: 10) || app.staticTexts["CAMERA"].exists)
        sleep(2)
        shot("live")
        let field = app.textFields.firstMatch
        find(field)
        field.tap()
        field.typeText("hello\n")
        XCTAssertTrue(app.staticTexts["(fake) Okay: hello"].waitForExistence(timeout: 5))
        shot("live-agent")
        let scan = app.buttons["Scan"].firstMatch
        find(scan)
        scan.tap()
        let progress = app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH[c] 'scanning'")).firstMatch
        XCTAssertTrue(progress.waitForExistence(timeout: 8))
        shot("live-scan")
    }

    func testDriveAndStop() throws {
        try launch("remote")
        let pad = app.staticTexts["FORWARD"].firstMatch
        find(pad)
        let top = pad.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 2))
        top.press(forDuration: 1.5, thenDragTo: top)
        app.buttons["STOP"].firstMatch.tap()
        XCTAssertTrue(app.staticTexts["Stop sent"].waitForExistence(timeout: 5))
        let button = app.buttons["3D"]
        find(button)
        button.tap()
        shot("remote-3d")
        app.buttons["Enlarge"].firstMatch.tap()
        XCTAssertTrue(app.buttons["Close"].waitForExistence(timeout: 5))
        shot("remote-3d-enlarged")
        app.buttons["Close"].tap()
        XCTAssertTrue(app.buttons["Enlarge"].waitForExistence(timeout: 5))
    }

    func testVideoPlays() throws {
        try launch("videos")
        let play = app.buttons.matching(NSPredicate(format: "label BEGINSWITH 'Play the video'")).firstMatch
        XCTAssertTrue(play.waitForExistence(timeout: 10))
        play.tap()
        XCTAssertTrue(app.buttons["Save or share"].waitForExistence(timeout: 10))
        sleep(3)
        shot("video")
        XCTAssertTrue(app.buttons["Save or share"].isEnabled)
        app.buttons["Save or share"].tap()
        sleep(2)
        shot("video-share")
    }

    func testJournalAndDialog() throws {
        try launch("admin")
        let log = app.buttons.matching(identifier: "Log")
        XCTAssertTrue(app.buttons["Restart"].firstMatch.waitForExistence(timeout: 10))
        // a dismissed question must not come back or block the next one
        for _ in 0..<2 {
            app.buttons["Restart"].firstMatch.tap()
            XCTAssertTrue(app.staticTexts["Restart picrawler-body.service?"].waitForExistence(timeout: 5))
            // a popover without Cancel on newer systems: tap beside it
            let cancel = app.buttons["Cancel"]
            if cancel.exists { cancel.tap() } else { app.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5)).tap() }
            XCTAssertTrue(app.staticTexts["Restart picrawler-body.service?"].waitForNonExistence(timeout: 5))
        }
        log.element(boundBy: 1).tap()                  // 0 is the page tab
        XCTAssertTrue(app.buttons["Follow"].waitForExistence(timeout: 5))
        app.buttons["Follow"].tap()
        sleep(4)
        shot("journal")
        XCTAssertTrue(app.staticTexts.matching(NSPredicate(format: "label CONTAINS 'line 2'")).firstMatch.exists)
    }

    func testSpeechLabel() throws {
        try launch("speech")
        let play = app.buttons["Play"].firstMatch
        find(play)
        play.tap()
        shot("speech")
    }

    func testSystem() throws {
        try launch("system")
        let check = app.buttons["Check again"]
        find(check)
        shot("system-hardware")
        app.swipeUp()
        app.swipeUp()
        shot("compass")
    }

    func testViewerSeesOnlyLiveAndLog() throws {
        try launch("remote", user: "guest")
        XCTAssertTrue(app.buttons["Live"].exists)
        XCTAssertTrue(app.buttons["Log"].exists)
        for title in ["Remote", "Admin", "MQTT", "System"] { XCTAssertFalse(app.buttons[title].exists, title) }
        shot("viewer")
    }
}
