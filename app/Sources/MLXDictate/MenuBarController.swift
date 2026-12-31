import AppKit
import AVFoundation
import Foundation

@MainActor
protocol MenuBarDelegate: AnyObject {
    func menuBarDidRequestToggleDictation()
    func menuBarDidToggleCleanup(_ enabled: Bool)
    func menuBarDidSelectLanguage(_ language: String)
    func menuBarDidSelectASRModel(_ modelID: String)
    func menuBarDidRequestOpenDictionary()
    func menuBarDidRequestOpenLog()
    func menuBarDidRequestRestartDaemon()
    func menuBarDidRequestAccessibilityPrompt()
    func menuBarDidRequestOpenMicSettings()
    func menuBarDidRequestOpenAccessibilitySettings()
    func menuBarDidRequestQuit()
}

@MainActor
final class MenuBarController: NSObject, NSMenuDelegate {
    weak var delegate: MenuBarDelegate?

    private let statusItem: NSStatusItem
    private let menu = NSMenu()

    private let statusMenuItem = NSMenuItem(title: "Starting MLXDictate...", action: nil, keyEquivalent: "")
    private let toggleDictationItem = NSMenuItem(title: "Start Dictation (⌥`)", action: #selector(onToggleDictation), keyEquivalent: "")
    private let cleanupItem = NSMenuItem(title: "LLM Cleanup (Fixes typos & fillers)", action: #selector(onToggleCleanup), keyEquivalent: "")

    private let languageMenu = NSMenu()
    private let asrModelMenu = NSMenu()
    private let historyMenu = NSMenu()
    private let permissionsMenu = NSMenu()
    private let micPermItem = NSMenuItem(title: "Microphone: Checking...", action: #selector(onOpenMicSettings), keyEquivalent: "")
    private let axPermItem = NSMenuItem(title: "Accessibility: Checking...", action: #selector(onPromptAccessibility), keyEquivalent: "")

    private var currentState: DictationState = .loadingModels("Starting...")
    private var currentConfig: DaemonConfig = .defaultLocal
    private var currentHistory: [HistoryItem] = []

    private let languageOptions: [(title: String, value: String)] = [
        ("Auto (English + Cantonese)", "auto"),
        ("Cantonese (廣東話)", "Cantonese"),
        ("English", "English"),
    ]

    private let modelOptions: [(title: String, value: String)] = [
        ("Qwen3-ASR 1.7B (8-bit, Best Accuracy)", "mlx-community/Qwen3-ASR-1.7B-8bit"),
        ("Qwen3-ASR 0.6B (8-bit, Fastest)", "mlx-community/Qwen3-ASR-0.6B-8bit"),
    ]

    override init() {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        super.init()
        menu.delegate = self
        setupMenu()
        statusItem.menu = menu
        updateStatusIcon(for: .loadingModels("Starting..."))
    }

    func update(state: DictationState, config: DaemonConfig, history: [HistoryItem]) {
        currentState = state
        currentConfig = config
        currentHistory = history
        refreshUI()
    }

    func menuWillOpen(_ menu: NSMenu) {
        refreshPermissionsItems()
    }

    private func setupMenu() {
        statusMenuItem.isEnabled = false
        menu.addItem(statusMenuItem)
        menu.addItem(.separator())

        toggleDictationItem.target = self
        menu.addItem(toggleDictationItem)

        cleanupItem.target = self
        menu.addItem(cleanupItem)

        let langRoot = NSMenuItem(title: "Language", action: nil, keyEquivalent: "")
        for opt in languageOptions {
            let item = NSMenuItem(title: opt.title, action: #selector(onSelectLanguage(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = opt.value
            languageMenu.addItem(item)
        }
        langRoot.submenu = languageMenu
        menu.addItem(langRoot)

        let modelRoot = NSMenuItem(title: "ASR Model", action: nil, keyEquivalent: "")
        for opt in modelOptions {
            let item = NSMenuItem(title: opt.title, action: #selector(onSelectASRModel(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = opt.value
            asrModelMenu.addItem(item)
        }
        modelRoot.submenu = asrModelMenu
        menu.addItem(modelRoot)

        menu.addItem(.separator())

        let dictItem = NSMenuItem(title: "Edit Custom Dictionary...", action: #selector(onOpenDictionary), keyEquivalent: "")
        dictItem.target = self
        menu.addItem(dictItem)

        let historyRoot = NSMenuItem(title: "Recent Transcriptions", action: nil, keyEquivalent: "")
        historyRoot.submenu = historyMenu
        menu.addItem(historyRoot)

        let permRoot = NSMenuItem(title: "Permissions", action: nil, keyEquivalent: "")
        micPermItem.target = self
        axPermItem.target = self
        permissionsMenu.addItem(micPermItem)
        permissionsMenu.addItem(axPermItem)
        let axSettingsItem = NSMenuItem(title: "Open Accessibility Settings...", action: #selector(onOpenAccessibilitySettings), keyEquivalent: "")
        axSettingsItem.target = self
        permissionsMenu.addItem(.separator())
        permissionsMenu.addItem(axSettingsItem)
        permRoot.submenu = permissionsMenu
        menu.addItem(permRoot)

        menu.addItem(.separator())

        let logItem = NSMenuItem(title: "Open Daemon Log", action: #selector(onOpenLog), keyEquivalent: "")
        logItem.target = self
        menu.addItem(logItem)

        let restartItem = NSMenuItem(title: "Restart MLX Daemon", action: #selector(onRestartDaemon), keyEquivalent: "")
        restartItem.target = self
        menu.addItem(restartItem)

        menu.addItem(.separator())

        let quitItem = NSMenuItem(title: "Quit MLXDictate", action: #selector(onQuit), keyEquivalent: "q")
        quitItem.target = self
        menu.addItem(quitItem)

        refreshUI()
    }

    private func refreshUI() {
        updateStatusIcon(for: currentState)

        switch currentState {
        case .loadingModels(let detail):
            statusMenuItem.title = detail
            toggleDictationItem.title = "Start Dictation (⌥`)"
            toggleDictationItem.isEnabled = false
        case .idle:
            let modelShort = currentConfig.asrModel.contains("0.6B") ? "Qwen3-ASR 0.6B" : "Qwen3-ASR 1.7B"
            statusMenuItem.title = currentConfig.cleanupEnabled
                ? "Ready (\(modelShort) + Qwen3-4B)"
                : "Ready (\(modelShort))"
            toggleDictationItem.title = "Start Dictation (⌥`)"
            toggleDictationItem.isEnabled = true
        case .warmingMic:
            statusMenuItem.title = "Starting microphone..."
            toggleDictationItem.title = "Stop Dictation (⌥`)"
            toggleDictationItem.isEnabled = true
        case .recording:
            statusMenuItem.title = "Recording..."
            toggleDictationItem.title = "Stop & Insert (⌥`)"
            toggleDictationItem.isEnabled = true
        case .processing(let detail):
            statusMenuItem.title = detail
            toggleDictationItem.title = "Processing..."
            toggleDictationItem.isEnabled = false
        case .error(let msg):
            statusMenuItem.title = "Error: \(msg)"
            toggleDictationItem.title = "Start Dictation (⌥`)"
            toggleDictationItem.isEnabled = true
        }

        cleanupItem.state = currentConfig.cleanupEnabled ? .on : .off

        for item in languageMenu.items {
            item.state = (item.representedObject as? String) == currentConfig.language ? .on : .off
        }

        for item in asrModelMenu.items {
            item.state = (item.representedObject as? String) == currentConfig.asrModel ? .on : .off
        }

        rebuildHistoryMenu()
        refreshPermissionsItems()
    }

    private func updateStatusIcon(for state: DictationState) {
        guard let button = statusItem.button else { return }
        let symbolName: String
        let description: String
        switch state {
        case .loadingModels, .processing:
            symbolName = "ellipsis.circle"
            description = "MLXDictate busy"
        case .idle:
            symbolName = "waveform.circle"
            description = "MLXDictate ready"
        case .warmingMic, .recording:
            symbolName = "mic.fill"
            description = "MLXDictate recording"
        case .error:
            symbolName = "exclamationmark.triangle"
            description = "MLXDictate error"
        }
        let image = NSImage(systemSymbolName: symbolName, accessibilityDescription: description)
        image?.isTemplate = true
        button.image = image
    }

    private func rebuildHistoryMenu() {
        historyMenu.removeAllItems()
        if currentHistory.isEmpty {
            let empty = NSMenuItem(title: "No recent transcriptions", action: nil, keyEquivalent: "")
            empty.isEnabled = false
            historyMenu.addItem(empty)
            return
        }

        for item in currentHistory.prefix(10) {
            let flat = item.text.replacingOccurrences(of: "\n", with: " ")
            let preview = flat.count > 64 ? String(flat.prefix(64)) + "…" : flat
            let menuItem = NSMenuItem(title: preview, action: #selector(onCopyHistoryItem(_:)), keyEquivalent: "")
            menuItem.target = self
            menuItem.representedObject = item.text
            menuItem.toolTip = item.text
            historyMenu.addItem(menuItem)
        }
    }

    private func refreshPermissionsItems() {
        let micStatus = AVCaptureDevice.authorizationStatus(for: .audio)
        let micGranted = micStatus == .authorized
        micPermItem.title = micGranted ? "✓ Microphone: Granted" : "⚠ Microphone: Grant in Settings..."

        let axGranted = HotkeyManager.isAccessibilityTrusted(prompt: false)
        axPermItem.title = axGranted ? "✓ Accessibility: Granted" : "⚠ Accessibility: Grant to enable ⌥`..."
    }

    // MARK: - Actions

    @objc private func onToggleDictation() {
        delegate?.menuBarDidRequestToggleDictation()
    }

    @objc private func onToggleCleanup() {
        delegate?.menuBarDidToggleCleanup(!currentConfig.cleanupEnabled)
    }

    @objc private func onSelectLanguage(_ sender: NSMenuItem) {
        guard let lang = sender.representedObject as? String else { return }
        delegate?.menuBarDidSelectLanguage(lang)
    }

    @objc private func onSelectASRModel(_ sender: NSMenuItem) {
        guard let model = sender.representedObject as? String else { return }
        delegate?.menuBarDidSelectASRModel(model)
    }

    @objc private func onOpenDictionary() {
        delegate?.menuBarDidRequestOpenDictionary()
    }

    @objc private func onCopyHistoryItem(_ sender: NSMenuItem) {
        guard let text = sender.representedObject as? String else { return }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
    }

    @objc private func onOpenMicSettings() {
        delegate?.menuBarDidRequestOpenMicSettings()
    }

    @objc private func onPromptAccessibility() {
        delegate?.menuBarDidRequestAccessibilityPrompt()
    }

    @objc private func onOpenAccessibilitySettings() {
        delegate?.menuBarDidRequestOpenAccessibilitySettings()
    }

    @objc private func onOpenLog() {
        delegate?.menuBarDidRequestOpenLog()
    }

    @objc private func onRestartDaemon() {
        delegate?.menuBarDidRequestRestartDaemon()
    }

    @objc private func onQuit() {
        delegate?.menuBarDidRequestQuit()
    }
}
