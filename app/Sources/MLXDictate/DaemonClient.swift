import Foundation

enum DaemonClientError: LocalizedError {
    case badResponse(Int, String)
    case sessionDisconnected(String)

    var errorDescription: String? {
        switch self {
        case .badResponse(let code, let body):
            return "Daemon error HTTP \(code): \(body)"
        case .sessionDisconnected(let msg):
            return msg
        }
    }
}

/// HTTP + WebSocket client for communicating with the local Python MLX daemon.
@MainActor
final class DaemonClient {
    let baseURL: URL
    private let session: URLSession

    private var webSocketTask: URLSessionWebSocketTask?
    private var stopContinuation: CheckedContinuation<FinalTranscript, Error>?
    private var isStopping = false
    private var wsReceiveCancelled = false

    var onSpeechState: ((Bool) -> Void)?
    var onPartialTranscript: ((String) -> Void)?
    var onCleaningStarted: ((String) -> Void)?

    init(host: String = "127.0.0.1", port: Int = 18421) {
        self.baseURL = URL(string: "http://\(host):\(port)")!
        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = 30
        config.timeoutIntervalForResource = 300
        self.session = URLSession(configuration: config)
    }

    // MARK: - HTTP Endpoints

    func health() async throws -> DaemonHealth {
        let url = baseURL.appendingPathComponent("health")
        let (data, resp) = try await session.data(from: url)
        try validateHTTP(resp, data: data)
        return try JSONDecoder().decode(DaemonHealth.self, from: data)
    }

    func fetchConfig() async throws -> DaemonConfig {
        let url = baseURL.appendingPathComponent("config")
        let (data, resp) = try await session.data(from: url)
        try validateHTTP(resp, data: data)
        return try JSONDecoder().decode(DaemonConfig.self, from: data)
    }

    func updateConfig(_ payload: ConfigUpdatePayload) async throws -> DaemonConfig {
        var req = URLRequest(url: baseURL.appendingPathComponent("config"))
        req.httpMethod = "PUT"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try JSONEncoder().encode(payload)
        let (data, resp) = try await session.data(for: req)
        try validateHTTP(resp, data: data)
        return try JSONDecoder().decode(DaemonConfig.self, from: data)
    }

    func fetchHistory(limit: Int = 10) async throws -> [HistoryItem] {
        var comps = URLComponents(url: baseURL.appendingPathComponent("history"), resolvingAgainstBaseURL: false)!
        comps.queryItems = [URLQueryItem(name: "limit", value: String(limit))]
        let (data, resp) = try await session.data(from: comps.url!)
        try validateHTTP(resp, data: data)
        return try JSONDecoder().decode(HistoryResponse.self, from: data).items
    }

    func transcribeBatch(
        wavData: Data,
        language: String,
        cleanupEnabled: Bool,
        surroundingText: String?
    ) async throws -> FinalTranscript {
        let boundary = "----MLXDictate-\(UUID().uuidString)"
        var req = URLRequest(url: baseURL.appendingPathComponent("transcribe"))
        req.httpMethod = "POST"
        req.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")

        var body = Data()
        body.append("--\(boundary)\r\n".data(using: .utf8)!)
        body.append("Content-Disposition: form-data; name=\"file\"; filename=\"dictation.wav\"\r\n".data(using: .utf8)!)
        body.append("Content-Type: audio/wav\r\n\r\n".data(using: .utf8)!)
        body.append(wavData)
        body.append("\r\n".data(using: .utf8)!)

        func appendField(_ name: String, _ value: String) {
            body.append("--\(boundary)\r\n".data(using: .utf8)!)
            body.append("Content-Disposition: form-data; name=\"\(name)\"\r\n\r\n".data(using: .utf8)!)
            body.append("\(value)\r\n".data(using: .utf8)!)
        }

        appendField("language", language)
        appendField("cleanup_enabled", cleanupEnabled ? "true" : "false")
        if let surroundingText, !surroundingText.isEmpty {
            appendField("surrounding_text", surroundingText)
        }
        body.append("--\(boundary)--\r\n".data(using: .utf8)!)
        req.httpBody = body

        let (data, resp) = try await session.data(for: req)
        try validateHTTP(resp, data: data)
        return try JSONDecoder().decode(FinalTranscript.self, from: data)
    }

    // MARK: - Streaming WebSocket Session

    func startSession(
        sessionId: String,
        language: String,
        cleanupEnabled: Bool,
        surroundingText: String?
    ) async throws {
        cancelSession()

        var comps = URLComponents(url: baseURL, resolvingAgainstBaseURL: false)!
        comps.scheme = "ws"
        comps.path = "/ws/dictate"
        let task = session.webSocketTask(with: comps.url!)
        webSocketTask = task
        isStopping = false
        wsReceiveCancelled = false
        task.resume()

        var startPayload: [String: Any] = [
            "type": "session.start",
            "session_id": sessionId,
            "language": language,
            "cleanup_enabled": cleanupEnabled,
        ]
        if let surroundingText, !surroundingText.isEmpty {
            startPayload["surrounding_text"] = surroundingText
        }
        let jsonBytes = try JSONSerialization.data(withJSONObject: startPayload)
        let jsonString = String(data: jsonBytes, encoding: .utf8)!
        try await task.send(.string(jsonString))

        let firstMsg = try await task.receive()
        if case .string(let text) = firstMsg,
           let obj = try? JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any],
           (obj["type"] as? String) == "session.started" {
            startReceiveLoop(task: task)
            return
        }
        throw DaemonClientError.sessionDisconnected("Daemon did not acknowledge session.start")
    }

    func sendPCM(_ data: Data) {
        guard !isStopping, let task = webSocketTask else { return }
        task.send(.data(data)) { error in
            if let error {
                NSLog("MLXDictate: WebSocket sendPCM error: %@", error.localizedDescription)
            }
        }
    }

    func stopSession() async throws -> FinalTranscript {
        guard let task = webSocketTask else {
            throw DaemonClientError.sessionDisconnected("WebSocket session is not connected")
        }
        isStopping = true
        let stopPayload = #"{"type":"session.stop"}"#
        try await task.send(.string(stopPayload))

        return try await withCheckedThrowingContinuation { continuation in
            if self.stopContinuation != nil {
                continuation.resume(throwing: DaemonClientError.sessionDisconnected("Duplicate stopSession call"))
                return
            }
            self.stopContinuation = continuation
        }
    }

    func cancelSession() {
        wsReceiveCancelled = true
        if let task = webSocketTask {
            task.send(.string(#"{"type":"session.cancel"}"#)) { _ in }
            task.cancel(with: .normalClosure, reason: nil)
        }
        webSocketTask = nil
        isStopping = false
        if let cont = stopContinuation {
            stopContinuation = nil
            cont.resume(throwing: CancellationError())
        }
    }

    private func startReceiveLoop(task: URLSessionWebSocketTask) {
        Task { [weak self] in
            while let self {
                do {
                    let message = try await task.receive()
                    guard !self.wsReceiveCancelled else { return }
                    if case .string(let text) = message {
                        self.handleServerText(text)
                    }
                } catch {
                    guard !self.wsReceiveCancelled else { return }
                    self.failPendingStop(error)
                    return
                }
            }
        }
    }

    private func handleServerText(_ text: String) {
        let data = Data(text.utf8)
        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let type = obj["type"] as? String else {
            return
        }

        switch type {
        case "speech.started":
            onSpeechState?(true)
        case "speech.stopped":
            onSpeechState?(false)
        case "transcript.segment":
            if let partial = obj["text"] as? String {
                onPartialTranscript?(partial)
            }
        case "transcript.cleaning":
            onCleaningStarted?((obj["raw_text"] as? String) ?? "")
        case "transcript.final":
            if let decoded = try? JSONDecoder().decode(FinalTranscript.self, from: data) {
                let cont = stopContinuation
                stopContinuation = nil
                webSocketTask?.cancel(with: .normalClosure, reason: nil)
                webSocketTask = nil
                isStopping = false
                cont?.resume(returning: decoded)
            }
        case "session.error":
            let msg = (obj["message"] as? String) ?? "Unknown daemon error"
            failPendingStop(DaemonClientError.sessionDisconnected(msg))
        default:
            break
        }
    }

    private func failPendingStop(_ error: Error) {
        webSocketTask = nil
        isStopping = false
        if let cont = stopContinuation {
            stopContinuation = nil
            cont.resume(throwing: error)
        }
    }

    private func validateHTTP(_ response: URLResponse, data: Data) throws {
        guard let http = response as? HTTPURLResponse else { return }
        guard (200..<300).contains(http.statusCode) else {
            let msg = String(data: data, encoding: .utf8) ?? ""
            throw DaemonClientError.badResponse(http.statusCode, msg)
        }
    }
}
