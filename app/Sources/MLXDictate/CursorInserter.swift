import AppKit
import ApplicationServices
import Carbon
import CryptoKit
import Foundation

/// Reads focused editor text via macOS Accessibility and inserts dictated text at the cursor
/// via AX MenuBar Paste (with Cmd+V fallback) while preserving and restoring the user's clipboard.
enum CursorInserter {
    private struct SavedPasteboardItem {
        let typesAndData: [(NSPasteboard.PasteboardType, Data)]
    }

    /// Read up to `maxChars` of text around the focused caret for context-aware LLM cleanup.
    static func readSurroundingText(maxChars: Int = 2000) -> String? {
        guard AXIsProcessTrusted() else { return nil }
        let systemWide = AXUIElementCreateSystemWide()
        guard let focused = copyElementAttribute(systemWide, kAXFocusedUIElementAttribute as CFString) else {
            return nil
        }

        if let fullValue = copyStringAttribute(focused, kAXValueAttribute as CFString), !fullValue.isEmpty {
            if let caretRange = copyCFRangeAttribute(focused, kAXSelectedTextRangeAttribute as CFString) {
                return sliceAroundCaret(fullValue, caretLocation: caretRange.location, maxChars: maxChars)
            }
            return String(fullValue.prefix(maxChars))
        }

        if let selected = copyStringAttribute(focused, kAXSelectedTextAttribute as CFString), !selected.isEmpty {
            return String(selected.prefix(maxChars))
        }

        return nil
    }

    /// Write `text` to the pasteboard, trigger Paste in the active app, and restore prior clipboard after 700ms.
    static func insertAtCursor(_ text: String) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }

        let pasteboard = NSPasteboard.general
        let savedItems = snapshotPasteboard(pasteboard)

        pasteboard.clearContents()
        pasteboard.setString(trimmed, forType: .string)
        let pastedChangeCount = pasteboard.changeCount
        let markerDigest = pasteMarkerDigest(text: trimmed, changeCount: pastedChangeCount)

        DispatchQueue.main.asyncAfter(deadline: .now() + 0.06) {
            if !performMenuBarPaste() {
                performSyntheticCommandV()
            }

            DispatchQueue.main.asyncAfter(deadline: .now() + 0.70) {
                guard pasteboard.changeCount == pastedChangeCount else { return }
                let currentText = pasteboard.string(forType: .string) ?? ""
                guard pasteMarkerDigest(text: currentText, changeCount: pasteboard.changeCount) == markerDigest else {
                    return
                }
                restorePasteboard(pasteboard, items: savedItems)
            }
        }
    }

    // MARK: - Accessibility Paste (mirrors ChatGPT early-bootstrap-100 AXMenuBar walker)

    private static func performMenuBarPaste() -> Bool {
        guard AXIsProcessTrusted() else { return false }
        let systemWide = AXUIElementCreateSystemWide()
        guard let focusedApp = copyElementAttribute(systemWide, kAXFocusedApplicationAttribute as CFString),
              let menuBar = copyElementAttribute(focusedApp, kAXMenuBarAttribute as CFString) else {
            return false
        }

        let localizedPaste = localizedPasteTitle()
        guard let pasteMenuItem = findPasteMenuItem(in: menuBar, localizedPasteTitle: localizedPaste) else {
            return false
        }

        let result = AXUIElementPerformAction(pasteMenuItem, kAXPressAction as CFString)
        return result == .success || result.rawValue == -25204 || result.rawValue == -25205
    }

    private static func findPasteMenuItem(in menuBar: AXUIElement, localizedPasteTitle: String) -> AXUIElement? {
        var stack: [AXUIElement] = [menuBar]
        var visited = 0
        var cmdVCandidate: AXUIElement?
        var ambiguousCmdV = false

        while let current = stack.popLast() {
            visited += 1
            if visited > 1000 {
                return nil
            }

            let role = copyStringAttribute(current, kAXRoleAttribute as CFString)
            if role == (kAXMenuItemRole as String) {
                let enabled = copyBoolAttribute(current, kAXEnabledAttribute as CFString) ?? false
                if enabled {
                    if let identifier = copyStringAttribute(current, kAXIdentifierAttribute as CFString),
                       identifier.range(of: "(?:^|[./_-])paste:?$", options: [.regularExpression, .caseInsensitive]) != nil {
                        return current
                    }

                    if let title = copyStringAttribute(current, kAXTitleAttribute as CFString),
                       title == "Paste" || title == localizedPasteTitle {
                        return current
                    }

                    let cmdChar = copyStringAttribute(current, kAXMenuItemCmdCharAttribute as CFString)
                    let cmdMods = copyIntAttribute(current, kAXMenuItemCmdModifiersAttribute as CFString)
                    if cmdChar?.lowercased() == "v", cmdMods == 0 {
                        if cmdVCandidate == nil {
                            cmdVCandidate = current
                        } else {
                            ambiguousCmdV = true
                        }
                    }
                }
            }

            if let children = copyChildren(current) {
                for child in children.reversed() {
                    stack.append(child)
                }
            }
        }

        return ambiguousCmdV ? nil : cmdVCandidate
    }

    private static func localizedPasteTitle() -> String {
        if let appKitBundle = Bundle(identifier: "com.apple.AppKit") {
            let localized = appKitBundle.localizedString(forKey: "Paste", value: "Paste", table: "MenuCommands")
            if !localized.isEmpty {
                return localized
            }
        }
        return "Paste"
    }

    private static func performSyntheticCommandV() {
        guard let source = CGEventSource(stateID: .combinedSessionState) else { return }
        let keyV = CGKeyCode(kVK_ANSI_V)
        if let keyDown = CGEvent(keyboardEventSource: source, virtualKey: keyV, keyDown: true),
           let keyUp = CGEvent(keyboardEventSource: source, virtualKey: keyV, keyDown: false) {
            keyDown.flags = .maskCommand
            keyUp.flags = .maskCommand
            keyDown.post(tap: .cghidEventTap)
            keyUp.post(tap: .cghidEventTap)
        }
    }

    // MARK: - Clipboard Snapshot & Restore

    private static func snapshotPasteboard(_ pasteboard: NSPasteboard) -> [SavedPasteboardItem] {
        guard let items = pasteboard.pasteboardItems else { return [] }
        return items.map { item in
            let pairs: [(NSPasteboard.PasteboardType, Data)] = item.types.compactMap { type in
                guard let data = item.data(forType: type) else { return nil }
                return (type, data)
            }
            return SavedPasteboardItem(typesAndData: pairs)
        }
    }

    private static func restorePasteboard(_ pasteboard: NSPasteboard, items: [SavedPasteboardItem]) {
        pasteboard.clearContents()
        guard !items.isEmpty else { return }
        let restored: [NSPasteboardItem] = items.compactMap { saved in
            guard !saved.typesAndData.isEmpty else { return nil }
            let item = NSPasteboardItem()
            for (type, data) in saved.typesAndData {
                item.setData(data, forType: type)
            }
            return item
        }
        if !restored.isEmpty {
            pasteboard.writeObjects(restored)
        }
    }

    private static func pasteMarkerDigest(text: String, changeCount: Int) -> String {
        let payload = Data("\(changeCount)|\(text)".utf8)
        let digest = SHA256.hash(data: payload)
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    // MARK: - AX Helpers

    private static func sliceAroundCaret(_ text: String, caretLocation: Int, maxChars: Int) -> String {
        let ns = text as NSString
        guard ns.length > maxChars else { return text }
        let safeCaret = max(0, min(ns.length, caretLocation))
        let half = maxChars / 2
        var start = max(0, safeCaret - half)
        let end = min(ns.length, start + maxChars)
        if end - start < maxChars {
            start = max(0, end - maxChars)
        }
        return ns.substring(with: NSRange(location: start, length: end - start))
    }

    private static func copyElementAttribute(_ element: AXUIElement, _ attr: CFString) -> AXUIElement? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, attr, &value) == .success, let value else {
            return nil
        }
        guard CFGetTypeID(value) == AXUIElementGetTypeID() else { return nil }
        return (value as! AXUIElement)
    }

    private static func copyStringAttribute(_ element: AXUIElement, _ attr: CFString) -> String? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, attr, &value) == .success, let value else {
            return nil
        }
        return value as? String
    }

    private static func copyBoolAttribute(_ element: AXUIElement, _ attr: CFString) -> Bool? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, attr, &value) == .success, let num = value as? NSNumber else {
            return nil
        }
        return num.boolValue
    }

    private static func copyIntAttribute(_ element: AXUIElement, _ attr: CFString) -> Int? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, attr, &value) == .success, let num = value as? NSNumber else {
            return nil
        }
        return num.intValue
    }

    private static func copyCFRangeAttribute(_ element: AXUIElement, _ attr: CFString) -> CFRange? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, attr, &value) == .success, let value else {
            return nil
        }
        guard CFGetTypeID(value) == AXValueGetTypeID() else { return nil }
        let axVal = value as! AXValue
        guard AXValueGetType(axVal) == .cfRange else { return nil }
        var range = CFRange()
        return AXValueGetValue(axVal, .cfRange, &range) ? range : nil
    }

    private static func copyChildren(_ element: AXUIElement) -> [AXUIElement]? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXChildrenAttribute as CFString, &value) == .success,
              let array = value as? [AXUIElement] else {
            return nil
        }
        return array
    }
}
