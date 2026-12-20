import Foundation
import SwiftUI

/// App state: finding the robot, logging in, and the live session.
@MainActor
final class AppModel: ObservableObject {
    enum Phase: Equatable {
        case searching
        case login(Robot)
        case connected(Robot)
    }

    @Published var phase: Phase = .searching
    @Published var message: String?
    @Published var busy = false
    @Published var onHotspot = false

    /// Short confirmations ("Stop sent"); errors go to `message`.
    @Published var notice: String?
    @Published private(set) var me: RobotClient.Me?

    /// New for every connection, so nothing of the last robot stays on screen.
    @Published private(set) var live = LiveData()
    let discovery = Discovery()
    private(set) var client: RobotClient?
    private var nextReport: (x: Double, y: Double, speed: Int)?
    private var reporting = false
    private var autoConnected = false
    private var liveTasks: [Task<Void, Never>] = []
    private var login: (user: String, password: String)?      // to log in again after the robot restarted

    var isAdmin: Bool { me?.isAdmin == true }

    var robotID: String { UserDefaults.standard.string(forKey: "robotID") ?? "1" }

    // MARK: finding the robot

    /// Bonjour first; if nothing shows up and the phone is on a PiCrawler
    /// hotspot, use the hotspot address directly.
    func start() {
        discovery.start()
        #if DEBUG
        // simulator runs against a mock: PICRAWLER_HOST="127.0.0.1:8443" (debug builds only)
        if let target = ProcessInfo.processInfo.environment["PICRAWLER_HOST"], !autoConnected {
            autoConnected = true
            choose(.manual(target))
            return
        }
        #endif
        Task {
            onHotspot = await Hotspot.onRobotHotspot()
            try? await Task.sleep(for: .seconds(3))
            if case .searching = phase, discovery.robots.isEmpty, onHotspot {
                choose(.hotspot(id: robotID))
            } else if case .searching = phase, discovery.robots.count == 1, let only = discovery.robots.first,
                      credentials(for: only) != nil {
                choose(only)       // exactly one robot and we know the login: go
            }
        }
    }

    func choose(_ robot: Robot) {
        if let (user, password) = credentials(for: robot) {
            Task { await login(robot, user: user, password: password, remember: true) }
        } else {
            phase = .login(robot)
        }
    }

    func joinHotspot(passphrase: String) async {
        busy = true
        defer { busy = false }
        do {
            try await Hotspot.join(robotID: robotID, passphrase: passphrase)
            Keychain.set(passphrase, for: "hotspot-\(robotID)")
            onHotspot = true
            try? await Task.sleep(for: .seconds(2))       // let DHCP finish
            choose(.hotspot(id: robotID))
        } catch {
            message = "Could not join \(Hotspot.ssid(robotID: robotID)): \(error.localizedDescription)"
        }
    }

    var savedHotspotPassphrase: String? { Keychain.get("hotspot-\(robotID)") }

    // MARK: login

    func login(_ robot: Robot, user: String, password: String, remember: Bool) async {
        busy = true
        defer { busy = false }
        let client = RobotClient(robot: robot)
        do {
            try await client.login(user: user, password: password)
            if remember {
                UserDefaults.standard.set(user, forKey: "user.\(robot.id)")
                Keychain.set(password, for: "login.\(robot.id)")
            }
            self.client = client
            self.login = (user, password)
            me = client.me
            message = nil
            phase = .connected(robot)
            startLive()
        } catch {
            client.close()
            message = error.localizedDescription
            phase = .login(robot)
        }
    }

    func credentials(for robot: Robot) -> (String, String)? {
        #if DEBUG
        // simulator screenshots: PICRAWLER_AUTOLOGIN="user:password" (debug builds only)
        if let auto = ProcessInfo.processInfo.environment["PICRAWLER_AUTOLOGIN"],
           let colon = auto.firstIndex(of: ":") {
            return (String(auto[..<colon]), String(auto[auto.index(after: colon)...]))
        }
        #endif
        guard let user = UserDefaults.standard.string(forKey: "user.\(robot.id)"),
              let password = Keychain.get("login.\(robot.id)") else { return nil }
        return (user, password)
    }

    func disconnect(forget: Bool = false) {
        liveTasks.forEach { $0.cancel() }
        liveTasks.removeAll()
        if forget, let robot = client?.robot {
            UserDefaults.standard.removeObject(forKey: "user.\(robot.id)")
            Keychain.delete("login.\(robot.id)")
            RobotClient.forget(robotID: robot.id)
        }
        if let client {
            Task { await client.logout(); client.close() }
        }
        client = nil
        login = nil
        me = nil
        live = LiveData()
        phase = .searching
        start()
    }

    // MARK: live session

    private func startLive() {
        guard let client else { return }
        liveTasks.forEach { $0.cancel() }
        let live = live
        liveTasks = [
            Task { [weak self] in
                while !Task.isCancelled {
                    do {
                        for try await (event, data) in client.events() {
                            if !live.linkUp { live.linkUp = true }
                            live.apply(event, data)
                        }
                    } catch let error as RobotClient.ClientError where error.sessionExpired {
                        await self?.loginAgain()
                    } catch {}
                    live.linkUp = false
                    try? await Task.sleep(for: .seconds(2))     // reconnect
                }
            },
            Task {
                while !Task.isCancelled {
                    do {
                        for try await jpeg in client.frames() {
                            live.frame = jpeg
                            live.videoError = nil
                        }
                    } catch {}
                    guard !Task.isCancelled else { return }
                    live.frame = nil                  // an old picture must not look live
                    live.videoError = "No video. Is the vision service running?"
                    try? await Task.sleep(for: .seconds(3))
                }
            },
        ]
    }

    /// The web service forgets its sessions when it restarts.
    private func loginAgain() async {
        guard let client, let login, case .connected(let robot) = phase else { return }
        do {
            try await client.login(user: login.user, password: login.password)
            me = client.me
        } catch let error as RobotClient.ClientError {
            if case .loginFailed = error {            // password changed meanwhile
                disconnect()
                message = "Please log in again."
                phase = .login(robot)
            }
        } catch {}                                    // not reachable: the event loop tries again
    }

    // MARK: commands

    /// Runs a request; a failure shows up as "<what>: <reason>". Returns whether it worked.
    @discardableResult
    func run(_ what: String, _ work: (RobotClient) async throws -> Void) async -> Bool {
        guard let client else { return false }
        do {
            try await work(client)
            return true
        } catch is CancellationError {
            return false
        } catch let error as URLError where error.code == .cancelled {
            return false
        } catch {
            message = "\(what): \(error.localizedDescription)"
            return false
        }
    }

    /// One report at a time, the newest wins: parallel requests may overtake each other, and an old
    /// "forward" arriving after the release would keep the crawler walking until the arbiter's timeout.
    func drive(x: Double, y: Double, speed: Int) {
        guard let client else { return }
        nextReport = (x, y, speed)
        guard !reporting else { return }
        reporting = true
        Task {
            while let report = nextReport {
                nextReport = nil
                try? await client.remote(x: report.x, y: report.y, speed: report.speed)
            }
            reporting = false
        }
    }

    func action(_ name: String, speed: Int) {
        Task { await run("Remote") { try await $0.remote(x: 0, y: 0, speed: speed, action: name) } }
    }

    func stop(sit: Bool = false) {
        Task {
            if await run("Stop failed", { try await $0.stop(sit: sit) }) {
                notice = sit ? "Stop sent, sitting down" : "Stop sent"
            }
        }
    }

    func toggleRecording() async {
        let path = live.recording.active ? "api/recording/stop" : "api/recording/start"
        await run("Recording") { try await $0.post(path, timeout: 30) }     // stopping finishes the file
    }
}
