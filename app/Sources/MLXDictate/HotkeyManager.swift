import ApplicationServices
import Carbon
import Foundation

/// Global event tap listening for Option + ` (tap-to-toggle) and Escape (cancel while recording).
final class HotkeyManager {
    var onToggle: (() -> Void)?
    var onCancel: (() -> Void)?
    var isRecordingActive: (() -> Bool)?

    private var eventTap: CFMachPort?
    private var runLoopSource: CFRunLoopSource?
    private var suppressNextGraveKeyUp = false

    var isRunning: Bool {
        eventTap != nil
    }

    static func isAccessibilityTrusted(prompt: Bool) -> Bool {
        let key = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
        let options = [key: prompt] as CFDictionary
        return AXIsProcessTrustedWithOptions(options)
    }

    @discardableResult
    func start() -> Bool {
        guard eventTap == nil else { return true }
        guard Self.isAccessibilityTrusted(prompt: false) else { return false }

        let mask =
            (1 << CGEventType.keyDown.rawValue)
            | (1 << CGEventType.keyUp.rawValue)
            | (1 << CGEventType.flagsChanged.rawValue)

        let refcon = Unmanaged.passUnretained(self).toOpaque()
        guard let tap = CGEvent.tapCreate(
            tap: .cgSessionEventTap,
            place: .headInsertEventTap,
            options: .defaultTap,
            eventsOfInterest: CGEventMask(mask),
            callback: { proxy, type, event, userInfo in
                guard let userInfo else {
                    return Unmanaged.passUnretained(event)
                }
                let manager = Unmanaged<HotkeyManager>.fromOpaque(userInfo).takeUnretainedValue()
                return manager.handleEvent(proxy: proxy, type: type, event: event)
            },
            userInfo: refcon
        ) else {
            return false
        }

        let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0)
        CFRunLoopAddSource(CFRunLoopGetMain(), source, .commonModes)
        CGEvent.tapEnable(tap: tap, enable: true)
        eventTap = tap
        runLoopSource = source
        return true
    }

    func stop() {
        if let source = runLoopSource {
            CFRunLoopRemoveSource(CFRunLoopGetMain(), source, .commonModes)
            runLoopSource = nil
        }
        if let tap = eventTap {
            CGEvent.tapEnable(tap: tap, enable: false)
            CFMachPortInvalidate(tap)
            eventTap = nil
        }
        suppressNextGraveKeyUp = false
    }

    deinit {
        stop()
    }

    private func handleEvent(
        proxy: CGEventTapProxy,
        type: CGEventType,
        event: CGEvent
    ) -> Unmanaged<CGEvent>? {
        if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
            if let tap = eventTap {
                CGEvent.tapEnable(tap: tap, enable: true)
            }
            return Unmanaged.passUnretained(event)
        }

        let keyCode = Int(event.getIntegerValueField(.keyboardEventKeycode))
        let flags = event.flags

        if type == .keyDown && keyCode == kVK_ANSI_Grave {
            let hasOption = flags.contains(.maskAlternate)
            let hasOtherShortcutMods = flags.contains(.maskCommand) || flags.contains(.maskControl) || flags.contains(.maskShift)
            if hasOption && !hasOtherShortcutMods {
                let isRepeat = event.getIntegerValueField(.keyboardEventAutorepeat) != 0
                suppressNextGraveKeyUp = true
                if !isRepeat {
                    DispatchQueue.main.async { [weak self] in
                        self?.onToggle?()
                    }
                }
                // Swallow Option+` so macOS never emits a dead-key grave accent.
                return nil
            }
        }

        if type == .keyUp && keyCode == kVK_ANSI_Grave && suppressNextGraveKeyUp {
            suppressNextGraveKeyUp = false
            return nil
        }

        if type == .keyDown && keyCode == kVK_Escape {
            let blockingMods: CGEventFlags = [.maskCommand, .maskControl, .maskAlternate, .maskShift]
            if flags.intersection(blockingMods).isEmpty, isRecordingActive?() == true {
                DispatchQueue.main.async { [weak self] in
                    self?.onCancel?()
                }
                return nil
            }
        }

        return Unmanaged.passUnretained(event)
    }
}
