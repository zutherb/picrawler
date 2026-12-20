import CryptoKit
import Foundation

/// Talks to the robot's web service: login, live events (SSE), the camera
/// stream (MJPEG), commands, files. Same API as the browser UI.
final class RobotClient: NSObject, URLSessionDataDelegate {
    enum ClientError: LocalizedError {
        case loginFailed, rateLimited, http(Int), refused(Int, String)

        /// The session is gone: the web service keeps sessions in memory, a restart ends them.
        var sessionExpired: Bool {
            switch self {
            case .http(401), .refused(401, _): return true
            default: return false
            }
        }

        var errorDescription: String? {
            switch self {
            case .loginFailed: return "Wrong user or password."
            case .rateLimited: return "Too many attempts, wait a minute."
            case .http(let code): return "The robot answered with HTTP \(code)."
            case .refused(_, let reason): return reason
            }
        }
    }

    struct Me: Decodable {
        let user: String
        let role: String
        let csrf: String
        var isAdmin: Bool { role == "admin" }
    }

    let robot: Robot
    private(set) var csrf: String?
    private(set) var me: Me?
    private let lock = NSLock()
    private var streams: [Int: (parser: JPEGFrameParser, continuation: AsyncThrowingStream<Data, Error>.Continuation)] = [:]
    private var sessionCookie: String?      // "picrawler_session=…", one per robot
    private lazy var session: URLSession = {
        let config = URLSessionConfiguration.default
        // the session cookie is handled by hand: one robot, one session
        config.httpShouldSetCookies = false
        config.httpCookieAcceptPolicy = .never
        config.timeoutIntervalForRequest = 10
        config.timeoutIntervalForResource = 24 * 3600         // streams run long
        return URLSession(configuration: config, delegate: self, delegateQueue: nil)
    }()

    init(robot: Robot) {
        self.robot = robot
    }

    // MARK: login

    /// The token of the login page's `picrawler_login_csrf` cookie.
    private func loginToken() async throws -> String {
        let (_, response) = try await session.data(from: robot.baseURL.appending(path: "login"))
        guard let http = response as? HTTPURLResponse,
              let header = http.value(forHTTPHeaderField: "Set-Cookie"),
              let pair = header.components(separatedBy: ";").first?.trimmingCharacters(in: .whitespaces),
              pair.hasPrefix("picrawler_login_csrf=") else {
            throw ClientError.loginFailed
        }
        return String(pair.dropFirst("picrawler_login_csrf=".count))
    }

    func login(user: String, password: String) async throws {
        // login CSRF: the login page sets a short-lived token cookie; the POST
        // must carry the same token as cookie and as form field
        let csrf = try await loginToken()
        var request = URLRequest(url: robot.baseURL.appending(path: "login"))
        request.httpMethod = "POST"
        request.setValue("application/x-www-form-urlencoded", forHTTPHeaderField: "Content-Type")
        request.setValue("picrawler_login_csrf=\(csrf)", forHTTPHeaderField: "Cookie")
        var form = URLComponents()
        form.queryItems = [URLQueryItem(name: "user", value: user), URLQueryItem(name: "password", value: password),
                           URLQueryItem(name: "csrf", value: csrf)]
        // URLComponents leaves "+" as it is, but in a form it means a space
        request.httpBody = form.percentEncodedQuery?.replacingOccurrences(of: "+", with: "%2B").data(using: .utf8)
        let (_, response) = try await session.data(for: request)     // redirects are not followed
        // the server answers 302: to "/" with a session cookie, or to "/login?error=…"
        guard let http = response as? HTTPURLResponse else { throw ClientError.loginFailed }
        let location = http.value(forHTTPHeaderField: "Location") ?? ""
        if location.contains("error=rate") { throw ClientError.rateLimited }
        guard http.statusCode == 302, !location.contains("/login"),
              let cookie = http.value(forHTTPHeaderField: "Set-Cookie")?
                .components(separatedBy: ";").first(where: { $0.hasPrefix("picrawler_session=") }) else {
            throw ClientError.loginFailed
        }
        sessionCookie = cookie
        let (data, meResponse) = try await session.data(for: self.request("api/me"))
        try check(meResponse, data)
        let me = try JSONDecoder().decode(Me.self, from: data)
        self.me = me
        self.csrf = me.csrf
    }

    /// Ends the session on the robot; errors do not matter, the app forgets it anyway.
    func logout() async { _ = try? await post("logout") }

    // MARK: commands

    func remote(x: Double, y: Double, speed: Int, action: String? = nil) async throws {
        var body: [String: Any] = ["x": x, "y": y, "speed": speed]
        if let action { body["action"] = action }
        try await post("api/remote", body, timeout: 3)
    }

    func stop(sit: Bool = false) async throws {
        try await post("api/stop", ["sit": sit])
    }

    // MARK: live data

    /// Server-sent events: (event name, payload). Lines without "event:" are "message".
    func events(_ path: String = "events", query: [String: String] = [:]) -> AsyncThrowingStream<(String, JSON), Error> {
        lines(path, query: query) { event, text in
            (try? JSON(data: Data(text.utf8))).map { (event, $0) }
        }
    }

    /// Server-sent events with plain text, e.g. the journal.
    func textEvents(_ path: String, query: [String: String] = [:]) -> AsyncThrowingStream<String, Error> {
        lines(path, query: query) { _, text in text }
    }

    private func lines<T>(_ path: String, query: [String: String],
                          _ convert: @escaping (String, String) -> T?) -> AsyncThrowingStream<T, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    var request = request(path, query)
                    request.timeoutInterval = 40        // the service sends a keepalive every 15 s
                    let (bytes, response) = try await session.bytes(for: request)
                    try check(response)
                    var event = "message"
                    // The server sends one "data:" line per event; the line reader
                    // skips the blank separator, so each data line completes an event.
                    for try await line in bytes.lines {
                        if line.hasPrefix("event:") {
                            event = line.dropFirst(6).trimmingCharacters(in: .whitespaces)
                        } else if line.hasPrefix("data:") {
                            let text = line.dropFirst(5)
                            if let item = convert(event, String(text.hasPrefix(" ") ? text.dropFirst() : text)) {
                                continuation.yield(item)
                            }
                            event = "message"
                        }
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    /// Camera stream: JPEG frames cut out of the multipart MJPEG response.
    /// Uses a data task with delegate callbacks: chunks, not single bytes.
    func frames() -> AsyncThrowingStream<Data, Error> {
        AsyncThrowingStream(bufferingPolicy: .bufferingNewest(2)) { continuation in
            let task = session.dataTask(with: request("stream.mjpg"))
            lock.withLock { streams[task.taskIdentifier] = (JPEGFrameParser(), continuation) }
            continuation.onTermination = { [weak self] _ in
                task.cancel()
                self?.lock.withLock { _ = self?.streams.removeValue(forKey: task.taskIdentifier) }
            }
            task.resume()
        }
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
                    completionHandler: @escaping (URLSession.ResponseDisposition) -> Void) {
        if let http = response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
            let entry = lock.withLock { streams.removeValue(forKey: dataTask.taskIdentifier) }
            entry?.continuation.finish(throwing: ClientError.http(http.statusCode))
            completionHandler(.cancel)
            return
        }
        completionHandler(.allow)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        lock.lock()
        guard var entry = streams[dataTask.taskIdentifier] else { lock.unlock(); return }
        let frames = entry.parser.feed([UInt8](data))
        streams[dataTask.taskIdentifier] = entry
        lock.unlock()
        frames.forEach { entry.continuation.yield($0) }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        let entry = lock.withLock { streams.removeValue(forKey: task.taskIdentifier) }
        if let error { entry?.continuation.finish(throwing: error) } else { entry?.continuation.finish() }
    }

    // MARK: HTTP helpers

    private func request(_ path: String, _ query: [String: String] = [:]) -> URLRequest {
        var url = robot.baseURL.appending(path: path)
        if !query.isEmpty, var components = URLComponents(url: url, resolvingAgainstBaseURL: false) {
            components.queryItems = query.sorted { $0.key < $1.key }.map { URLQueryItem(name: $0.key, value: $0.value) }
            components.percentEncodedQuery = components.percentEncodedQuery?.replacingOccurrences(of: "+", with: "%2B")
            url = components.url ?? url
        }
        var request = URLRequest(url: url)
        if let sessionCookie { request.setValue(sessionCookie, forHTTPHeaderField: "Cookie") }
        return request
    }

    func data(_ path: String, _ query: [String: String] = [:]) async throws -> Data {
        let (data, response) = try await session.data(for: request(path, query))
        try check(response, data)
        return data
    }

    func get(_ path: String, _ query: [String: String] = [:]) async throws -> JSON {
        try JSON(data: try await data(path, query))
    }

    func text(_ path: String, _ query: [String: String] = [:]) async throws -> String {
        String(decoding: try await data(path, query), as: UTF8.self)
    }

    @discardableResult
    func post(_ path: String, _ body: [String: Any] = [:], timeout: TimeInterval = 10) async throws -> JSON {
        var request = request(path)
        request.httpMethod = "POST"
        request.timeoutInterval = timeout
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue(csrf, forHTTPHeaderField: "X-CSRF-Token")
        request.httpBody = try JSONSerialization.data(withJSONObject: body)
        let (data, response) = try await session.data(for: request)
        try check(response, data)
        return (try? JSON(data: data)) ?? JSON(nil)
    }

    /// Saves a file under `name` in a fresh temporary folder (the caller deletes the folder).
    func download(_ path: String, _ query: [String: String] = [:], as name: String,
                  progress: @escaping @Sendable (Double) -> Void = { _ in }) async throws -> URL {
        let watcher = DownloadProgress(progress)
        let (file, response) = try await session.download(for: request(path, query), delegate: watcher)
        do {
            try check(response)
            let folder = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            let target = folder.appending(path: name)
            try FileManager.default.moveItem(at: file, to: target)
            return target
        } catch {
            try? FileManager.default.removeItem(at: file)
            throw error
        }
    }

    /// Errors come as {"error": "…"}; show that reason instead of the bare code.
    private func check(_ response: URLResponse, _ body: Data? = nil) throws {
        guard let http = response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) else { return }
        if let body, let reason = (try? JSON(data: body))?["error"].string {
            throw ClientError.refused(http.statusCode, reason)
        }
        throw ClientError.http(http.statusCode)
    }

    /// Closes all connections; the client is not usable afterwards.
    func close() { session.invalidateAndCancel() }

    // MARK: redirects

    /// Never follow redirects: the login answer must be read as it is, and
    /// API calls do not redirect.
    func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void) {
        completionHandler(nil)
    }

    // MARK: trust on first use

    /// A certificate the device trusts (signed by the robot's local CA once its
    /// ca.crt is installed and fully trusted) is accepted as is, so renewals
    /// need no new pin. Otherwise (self-signed, CA not installed) the first
    /// connection pins the fingerprint; later ones must present the same one.
    func urlSession(_ session: URLSession, didReceive challenge: URLAuthenticationChallenge,
                    completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void) {
        guard challenge.protectionSpace.authenticationMethod == NSURLAuthenticationMethodServerTrust,
              let trust = challenge.protectionSpace.serverTrust,
              let chain = SecTrustCopyCertificateChain(trust) as? [SecCertificate],
              let leaf = chain.first else {
            completionHandler(.performDefaultHandling, nil)
            return
        }
        if SecTrustEvaluateWithError(trust, nil) {
            completionHandler(.useCredential, URLCredential(trust: trust))
            return
        }
        let fingerprint = SHA256.hash(data: SecCertificateCopyData(leaf) as Data)
            .map { String(format: "%02x", $0) }.joined()
        let key = "pin.\(robot.id)"
        if let pinned = UserDefaults.standard.string(forKey: key) {
            guard pinned == fingerprint else {
                completionHandler(.cancelAuthenticationChallenge, nil)
                return
            }
        } else {
            UserDefaults.standard.set(fingerprint, forKey: key)
        }
        completionHandler(.useCredential, URLCredential(trust: trust))
    }

    static func forget(robotID: String) {
        UserDefaults.standard.removeObject(forKey: "pin.\(robotID)")
    }
}

/// Reports a download's progress (0…1).
private final class DownloadProgress: NSObject, URLSessionTaskDelegate {
    private let report: @Sendable (Double) -> Void
    private var observation: NSKeyValueObservation?

    init(_ report: @escaping @Sendable (Double) -> Void) { self.report = report }

    func urlSession(_ session: URLSession, didCreateTask task: URLSessionTask) {
        observation = task.progress.observe(\.fractionCompleted) { [report] progress, _ in
            report(progress.fractionCompleted)
        }
    }
}

/// Cuts complete JPEGs (FFD8 … FFD9) out of a byte stream, independent of
/// the multipart boundaries around them.
struct JPEGFrameParser {
    private var buffer = [UInt8]()
    private let maxBuffer = 2 * 1024 * 1024

    mutating func feed(_ bytes: [UInt8]) -> [Data] {
        buffer.append(contentsOf: bytes)
        var frames = [Data]()
        while let start = find(0xFF, 0xD8, from: 0), let end = find(0xFF, 0xD9, from: start + 2) {
            frames.append(Data(buffer[start...end + 1]))
            buffer.removeSubrange(0...end + 1)
        }
        if buffer.count > maxBuffer { buffer.removeAll() }    // garbage, start over
        return frames
    }

    private func find(_ a: UInt8, _ b: UInt8, from: Int) -> Int? {
        guard buffer.count >= 2, from < buffer.count - 1 else { return nil }
        for i in from..<(buffer.count - 1) where buffer[i] == a && buffer[i + 1] == b {
            return i
        }
        return nil
    }
}
