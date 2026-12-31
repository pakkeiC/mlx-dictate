import AppKit
import Foundation

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    private let daemonClient = DaemonClient()
    private let audioEngine = AudioCaptureEngine()
    private let hotkeyManager = HotkeyManager()
    private let pillWindow = FloatingPillWindow()
    private var menuBar: MenuBarController!

    private var state: DictationState = .loadingModels("Starting MLX daemon...")
    private var config: DaemonConfig = .defaultLocal
    private var history: [HistoryItem] = []

    private var daemonProcess: Process?
    private var healthPollTimer: Timer?
    private var hotkeyRetryTimer: Timer?
    private var activeSessionId: String?
    private var activeSurroundingText: String?
    private var pendingPreConnectPCM: [Data] = []
    private var wsConnectedForSession = false
    private var isFinishingSession = false

    private let dataDir: URL = {
        if let env = ProcessInfo.processInfo.environment["MLX_DICTATE_DATA_DIR"], !env.isEmpty {
            return URL(fileURLWithPath: (env as NSString).expandingTildeInPath)
        }
        return FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".mlx-dictate")
    }()

    private var daemonLogURL: URL {
        dataDir.appendingPathComponent("daemon.log")
    }

    private var dictionaryURL: URL {
        dataDir.appendingPathComponent("dictionary.txt")
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)

        menuBar = MenuBarController()
        menuBar.delegate = self

        wireDaemonClientCallbacks()
        wireAudioCallbacks()
        wireHotkeyManager()

        pillWindow.prewarm()
        audioEngine.prewarm()

        ensureAccessibilityAndHotkey()
        Task {
            await ensureDaemonRunningAndPoll()
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        healthPollTimer?.invalidate()
        hotkeyRetryTimer?.invalidate()
        hotkeyManager.stop()
        daemonClient.cancelSession()
        terminateManagedDaemon()
    }

    // MARK: - Wiring

    private func wireDaemonClientCallbacks() {
        daemonClient.onSpeechState = { [weak self] active in
            self?.pillWindow.updateSpeechActive(active)
        }
        daemonClient.onPartialTranscript = { [weak self] partial in
            self?.pillWindow.updatePartialText(partial)
        }
        daemonClient.onCleaningStarted = { [weak self] _ in
            guard let self, self.isFinishingSession else { return }
            self.setState(.processing("Cleaning up..."))
            self.pillWindow.showProcessing("Cleaning up...")
        }
    }

    private func wireAudioCallbacks() {
        audioEngine.onLevelsUpdate = { [weak self] levels in
            self?.pillWindow.updateLevels(levels)
        }
        audioEngine.onCaptureReady = { [weak self] in
            guard let self, self.state == .warmingMic else { return }
            self.setState(.recording)
            self.pillWindow.showRecording()
        }
        audioEngine.onPCMChunk = { [weak self] data in
            guard let self else { return }
            if self.wsConnectedForSession {
                self.daemonClient.sendPCM(data)
            } else if self.state.isActiveRecording || self.isFinishingSession {
                self.pendingPreConnectPCM.append(data)
            }
        }
        audioEngine.onError = { [weak self] error in
            guard let self else { return }
            NSLog("MLXDictate audio error: %@", error.localizedDescription)
            self.handleDictationFailure(error.localizedDescription)
        }
    }

    private func wireHotkeyManager() {
        hotkeyManager.isRecordingActive = { [weak self] in
            self?.state.isActiveRecording ?? false
        }
        hotkeyManager.onToggle = { [weak self] in
            self?.toggleDictation()
        }
        hotkeyManager.onCancel = { [weak self] in
            self?.cancelDictation()
        }
    }

    private func ensureAccessibilityAndHotkey() {
        if HotkeyManager.isAccessibilityTrusted(prompt: true) {
            hotkeyManager.start()
        }
        if !hotkeyManager.isRunning {
            hotkeyRetryTimer?.invalidate()
            hotkeyRetryTimer = Timer.scheduledTimer(withTimeInterval: 1.5, repeats: true) { [weak self] timer in
                Task { @MainActor in
                    guard let self else {
                        timer.invalidate()
                        return
                    }
                    if self.hotkeyManager.start() {
                        timer.invalidate()
                        self.hotkeyRetryTimer = nil
                    }
                }
            }
        }
    }

    // MARK: - Daemon Subprocess Management

    private func ensureDaemonRunningAndPoll() async {
        if (try? await daemonClient.health()) == nil {
            launchDaemonSubprocess()
        }
        await refreshFromDaemon()
        startHealthPolling()
    }

    private func launchDaemonSubprocess() {
        try? FileManager.default.createDirectory(at: dataDir, withIntermediateDirectories: true)

        guard let uvPath = resolveUVPath() else {
            setState(.error("uv not found in PATH"))
            pillWindow.showToast("Could not find `uv` to launch MLX daemon.", isError: true)
            return
        }
        guard let daemonDir = resolveDaemonDirectory() else {
            setState(.error("daemon directory not found"))
            pillWindow.showToast("Could not locate MLXDictate daemon directory.", isError: true)
            return
        }

        rotateDaemonLogIfNeeded(maxBytes: 5 * 1024 * 1024)
        FileManager.default.createFile(atPath: daemonLogURL.path, contents: nil)
        let logHandle = try? FileHandle(forWritingTo: daemonLogURL)
        logHandle?.seekToEndOfFile()

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: uvPath)
        proc.arguments = ["run", "--directory", daemonDir.path, "mlx-dictate-daemon"]

        var env = ProcessInfo.processInfo.environment
        let extraPath = "/opt/homebrew/bin:/usr/local/bin:\(FileManager.default.homeDirectoryForCurrentUser.path)/.local/bin"
        env["PATH"] = extraPath + ":" + (env["PATH"] ?? "/usr/bin:/bin")
        proc.environment = env

        if let logHandle {
            proc.standardOutput = logHandle
            proc.standardError = logHandle
        }

        proc.terminationHandler = { [weak self] process in
            Task { @MainActor in
                guard let self, self.daemonProcess === process else { return }
                self.daemonProcess = nil
                if process.terminationStatus != 0 {
                    self.setState(.error("Daemon exited (\(process.terminationStatus))"))
                }
            }
        }

        do {
            try proc.run()
            daemonProcess = proc
        } catch {
            setState(.error("Failed to start daemon"))
            pillWindow.showToast("Failed to launch daemon: \(error.localizedDescription)", isError: true)
        }
    }

    private func terminateManagedDaemon() {
        guard let proc = daemonProcess, proc.isRunning else { return }
        proc.terminate()
        daemonProcess = nil
    }

    private func resolveUVPath() -> String? {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let candidates = [
            ProcessInfo.processInfo.environment["MLX_DICTATE_UV_BIN"],
            "\(home)/.local/bin/uv",
            "/opt/homebrew/bin/uv",
            "/usr/local/bin/uv",
        ].compactMap { $0 }

        for path in candidates where FileManager.default.isExecutableFile(atPath: path) {
            return path
        }
        if let pathEnv = ProcessInfo.processInfo.environment["PATH"] {
            for dir in pathEnv.split(separator: ":") {
                let candidate = "\(dir)/uv"
                if FileManager.default.isExecutableFile(atPath: candidate) {
                    return candidate
                }
            }
        }
        return nil
    }

    private func resolveDaemonDirectory() -> URL? {
        if let envDir = ProcessInfo.processInfo.environment["MLX_DICTATE_DAEMON_DIR"], !envDir.isEmpty {
            let url = URL(fileURLWithPath: (envDir as NSString).expandingTildeInPath)
            if FileManager.default.fileExists(atPath: url.appendingPathComponent("pyproject.toml").path) {
                return url
            }
        }

        if let resourceFile = Bundle.main.url(forResource: "daemon-path", withExtension: "txt"),
           let raw = try? String(contentsOf: resourceFile, encoding: .utf8) {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            let url = URL(fileURLWithPath: trimmed)
            if FileManager.default.fileExists(atPath: url.appendingPathComponent("pyproject.toml").path) {
                return url
            }
        }

        var probe = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        for _ in 0..<6 {
            let candidate = probe.appendingPathComponent("daemon")
            if FileManager.default.fileExists(atPath: candidate.appendingPathComponent("pyproject.toml").path) {
                return candidate
            }
            probe = probe.deletingLastPathComponent()
        }

        var bundleProbe = Bundle.main.bundleURL
        for _ in 0..<6 {
            let candidate = bundleProbe.appendingPathComponent("daemon")
            if FileManager.default.fileExists(atPath: candidate.appendingPathComponent("pyproject.toml").path) {
                return candidate
            }
            bundleProbe = bundleProbe.deletingLastPathComponent()
        }
        return nil
    }

    private var healthPollInterval: TimeInterval = 1.0
    private var hasFetchedInitialDaemonState = false

    private func rotateDaemonLogIfNeeded(maxBytes: UInt64) {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: daemonLogURL.path),
              let fileSize = attrs[.size] as? UInt64,
              fileSize > maxBytes else {
            return
        }
        let backupURL = dataDir.appendingPathComponent("daemon.log.1")
        try? FileManager.default.removeItem(at: backupURL)
        try? FileManager.default.moveItem(at: daemonLogURL, to: backupURL)
    }

    private func startHealthPolling(interval: TimeInterval = 1.0) {
        healthPollTimer?.invalidate()
        healthPollInterval = interval
        healthPollTimer = Timer.scheduledTimer(withTimeInterval: interval, repeats: true) { [weak self] _ in
            Task { @MainActor in
                await self?.refreshFromDaemon()
            }
        }
    }

    private func refreshFromDaemon() async {
        do {
            let health = try await daemonClient.health()
            let wasReady = (state == .idle)
            let isNowReady = (health.status == "ready")

            if !hasFetchedInitialDaemonState || (!wasReady && isNowReady) {
                if let fetchedCfg = try? await daemonClient.fetchConfig() {
                    config = fetchedCfg
                }
                if let fetchedHist = try? await daemonClient.fetchHistory(limit: 10) {
                    history = fetchedHist
                }
                hasFetchedInitialDaemonState = true
            }

            if !state.isActiveRecording && !isFinishingSession {
                switch health.status {
                case "ready":
                    setState(.idle)
                case "error":
                    setState(.error(health.detail))
                default:
                    setState(.loadingModels(health.detail))
                }
            }

            let desiredInterval: TimeInterval = isNowReady ? 10.0 : 1.0
            if healthPollInterval != desiredInterval {
                startHealthPolling(interval: desiredInterval)
            }
        } catch {
            hasFetchedInitialDaemonState = false
            if !state.isActiveRecording && !isFinishingSession {
                setState(.loadingModels("Waiting for MLX daemon..."))
            }
            if healthPollInterval != 1.0 {
                startHealthPolling(interval: 1.0)
            }
        }
    }

    // MARK: - Dictation Flow

    private func toggleDictation() {
        if isFinishingSession {
            return
        }
        if state.isActiveRecording {
            Task { await stopAndInsertDictation() }
            return
        }
        Task { await startDictation() }
    }

    private func startDictation() async {
        if case .loadingModels(let detail) = state {
            pillWindow.showToast(detail, isError: false)
            return
        }

        let micAllowed = await AudioCaptureEngine.requestMicrophonePermission()
        guard micAllowed else {
            pillWindow.showToast("Allow Microphone access in System Settings → Privacy & Security.", isError: true)
            return
        }

        let sessionId = UUID().uuidString
        activeSessionId = sessionId
        activeSurroundingText = CursorInserter.readSurroundingText(maxChars: 2000)
        pendingPreConnectPCM.removeAll(keepingCapacity: true)
        wsConnectedForSession = false

        setState(.warmingMic)
        pillWindow.showWarming()
        NSSound(named: NSSound.Name("Tink"))?.play()

        do {
            try audioEngine.start()
        } catch {
            activeSessionId = nil
            setState(.error(error.localizedDescription))
            pillWindow.showToast("Microphone start failed: \(error.localizedDescription)", isError: true)
            return
        }

        do {
            try await daemonClient.startSession(
                sessionId: sessionId,
                language: config.language,
                cleanupEnabled: config.cleanupEnabled,
                surroundingText: activeSurroundingText
            )
            guard activeSessionId == sessionId, state.isActiveRecording, !isFinishingSession else {
                daemonClient.cancelSession()
                return
            }
            wsConnectedForSession = true
            for chunk in pendingPreConnectPCM {
                daemonClient.sendPCM(chunk)
            }
            pendingPreConnectPCM.removeAll(keepingCapacity: false)
        } catch {
            // Keep recording into WAV buffer; stopAndInsertDictation will fall back to HTTP /transcribe
            NSLog("MLXDictate WS connect failed (will use batch HTTP fallback): %@", error.localizedDescription)
            wsConnectedForSession = false
        }
    }

    private func stopAndInsertDictation() async {
        guard state.isActiveRecording, !isFinishingSession else { return }
        isFinishingSession = true
        defer {
            isFinishingSession = false
            activeSessionId = nil
            wsConnectedForSession = false
            pendingPreConnectPCM.removeAll(keepingCapacity: false)
        }

        NSSound(named: NSSound.Name("Pop"))?.play()
        setState(.processing(config.cleanupEnabled ? "Transcribing & cleaning..." : "Transcribing..."))
        pillWindow.showProcessing(config.cleanupEnabled ? "Cleaning up..." : "Transcribing...")

        let captured = await audioEngine.stopAsync(sendTrailingSilence: true)

        guard captured.durationMs >= 250.0, captured.hadSignal else {
            daemonClient.cancelSession()
            pillWindow.hide()
            setState(.idle)
            return
        }

        var finalText = ""
        do {
            if wsConnectedForSession {
                for chunk in pendingPreConnectPCM {
                    daemonClient.sendPCM(chunk)
                }
                pendingPreConnectPCM.removeAll(keepingCapacity: false)
                let result = try await daemonClient.stopSession()
                finalText = result.text
            } else {
                let result = try await daemonClient.transcribeBatch(
                    wavData: captured.wavData,
                    language: config.language,
                    cleanupEnabled: config.cleanupEnabled,
                    surroundingText: activeSurroundingText
                )
                finalText = result.text
            }
        } catch {
            NSLog("MLXDictate WS stop failed, attempting HTTP batch fallback: %@", error.localizedDescription)
            do {
                let fallback = try await daemonClient.transcribeBatch(
                    wavData: captured.wavData,
                    language: config.language,
                    cleanupEnabled: config.cleanupEnabled,
                    surroundingText: activeSurroundingText
                )
                finalText = fallback.text
            } catch {
                handleDictationFailure("Transcription failed: \(error.localizedDescription)")
                return
            }
        }

        pillWindow.hide()
        setState(.idle)

        let trimmed = finalText.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty {
            CursorInserter.insertAtCursor(trimmed)
        }

        if let refreshed = try? await daemonClient.fetchHistory(limit: 10) {
            history = refreshed
            menuBar.update(state: state, config: config, history: history)
        }
    }

    private func cancelDictation() {
        guard state.isActiveRecording else { return }
        activeSessionId = nil
        wsConnectedForSession = false
        pendingPreConnectPCM.removeAll(keepingCapacity: false)
        _ = audioEngine.stop(sendTrailingSilence: false)
        daemonClient.cancelSession()
        pillWindow.hide()
        setState(.idle)
    }

    private func handleDictationFailure(_ message: String) {
        activeSessionId = nil
        wsConnectedForSession = false
        pendingPreConnectPCM.removeAll(keepingCapacity: false)
        _ = audioEngine.stop(sendTrailingSilence: false)
        daemonClient.cancelSession()
        setState(.idle)
        pillWindow.showToast(message, isError: true)
    }

    private func setState(_ newState: DictationState) {
        state = newState
        menuBar.update(state: state, config: config, history: history)
    }
}

// MARK: - MenuBarDelegate

extension AppDelegate: MenuBarDelegate {
    func menuBarDidRequestToggleDictation() {
        toggleDictation()
    }

    func menuBarDidToggleCleanup(_ enabled: Bool) {
        Task {
            if let updated = try? await daemonClient.updateConfig(ConfigUpdatePayload(cleanupEnabled: enabled)) {
                config = updated
                menuBar.update(state: state, config: config, history: history)
            }
        }
    }

    func menuBarDidSelectLanguage(_ language: String) {
        Task {
            if let updated = try? await daemonClient.updateConfig(ConfigUpdatePayload(language: language)) {
                config = updated
                menuBar.update(state: state, config: config, history: history)
            }
        }
    }

    func menuBarDidSelectASRModel(_ modelID: String) {
        Task {
            if let updated = try? await daemonClient.updateConfig(ConfigUpdatePayload(asrModel: modelID)) {
                config = updated
                setState(.loadingModels("Switching ASR model..."))
            }
        }
    }

    func menuBarDidRequestOpenDictionary() {
        try? FileManager.default.createDirectory(at: dataDir, withIntermediateDirectories: true)
        if !FileManager.default.fileExists(atPath: dictionaryURL.path) {
            let header = "# MLXDictate Custom Dictionary\n# One term per line (max 100 entries).\n"
            try? header.write(to: dictionaryURL, atomically: true, encoding: .utf8)
        }
        NSWorkspace.shared.open(dictionaryURL)
    }

    func menuBarDidRequestOpenLog() {
        try? FileManager.default.createDirectory(at: dataDir, withIntermediateDirectories: true)
        if !FileManager.default.fileExists(atPath: daemonLogURL.path) {
            FileManager.default.createFile(atPath: daemonLogURL.path, contents: nil)
        }
        NSWorkspace.shared.open(daemonLogURL)
    }

    func menuBarDidRequestRestartDaemon() {
        terminateManagedDaemon()
        setState(.loadingModels("Restarting MLX daemon..."))
        Task {
            try? await Task.sleep(nanoseconds: 300_000_000)
            await ensureDaemonRunningAndPoll()
        }
    }

    func menuBarDidRequestAccessibilityPrompt() {
        _ = HotkeyManager.isAccessibilityTrusted(prompt: true)
        _ = hotkeyManager.start()
    }

    func menuBarDidRequestOpenMicSettings() {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone") {
            NSWorkspace.shared.open(url)
        }
    }

    func menuBarDidRequestOpenAccessibilitySettings() {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility") {
            NSWorkspace.shared.open(url)
        }
    }

    func menuBarDidRequestQuit() {
        NSApp.terminate(nil)
    }
}
