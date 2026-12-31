import AppKit
import Combine
import SwiftUI

@MainActor
final class FloatingPillViewModel: ObservableObject {
    enum Mode {
        case hidden
        case warming
        case recording
        case processing(String)
        case toast(String, isError: Bool)
    }

    @Published var mode: Mode = .hidden
    @Published var levels: [Double] = [Double](repeating: 0.08, count: 14)
    @Published var partialText: String = ""
    @Published var speechActive: Bool = false
}

struct FloatingPillView: View {
    @ObservedObject var viewModel: FloatingPillViewModel

    var body: some View {
        Group {
            switch viewModel.mode {
            case .hidden:
                EmptyView()
            case .warming:
                pillContainer {
                    HStack(spacing: 10) {
                        ProgressView()
                            .controlSize(.small)
                            .colorScheme(.dark)
                        Text("Starting microphone...")
                            .font(.system(size: 13, weight: .medium))
                            .foregroundStyle(.white.opacity(0.9))
                    }
                }
            case .recording:
                pillContainer {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack(spacing: 10) {
                            Circle()
                                .fill(viewModel.speechActive ? Color.green : Color.red)
                                .frame(width: 8, height: 8)
                                .shadow(color: (viewModel.speechActive ? Color.green : Color.red).opacity(0.75), radius: 4)

                            WaveformBarsView(levels: viewModel.levels)

                            Text("⌥` stop · Esc cancel")
                                .font(.system(size: 11, weight: .medium))
                                .foregroundStyle(.white.opacity(0.55))
                        }

                        if !viewModel.partialText.isEmpty {
                            Text(viewModel.partialText)
                                .font(.system(size: 13))
                                .foregroundStyle(.white.opacity(0.95))
                                .lineLimit(2)
                                .truncationMode(.head)
                                .fixedSize(horizontal: false, vertical: true)
                                .frame(maxWidth: 420, alignment: .leading)
                        }
                    }
                }
            case .processing(let label):
                pillContainer {
                    HStack(spacing: 10) {
                        ProgressView()
                            .controlSize(.small)
                            .colorScheme(.dark)
                        Text(label)
                            .font(.system(size: 13, weight: .medium))
                            .foregroundStyle(.white.opacity(0.92))
                        if !viewModel.partialText.isEmpty {
                            Text("· \(viewModel.partialText)")
                                .font(.system(size: 12))
                                .foregroundStyle(.white.opacity(0.65))
                                .lineLimit(1)
                                .truncationMode(.head)
                                .frame(maxWidth: 260, alignment: .leading)
                        }
                    }
                }
            case .toast(let message, let isError):
                pillContainer {
                    HStack(spacing: 8) {
                        Image(systemName: isError ? "exclamationmark.triangle.fill" : "checkmark.circle.fill")
                            .foregroundStyle(isError ? Color.orange : Color.green)
                            .font(.system(size: 13))
                        Text(message)
                            .font(.system(size: 12.5, weight: .medium))
                            .foregroundStyle(.white.opacity(0.92))
                            .lineLimit(2)
                            .frame(maxWidth: 360, alignment: .leading)
                    }
                }
            }
        }
        .padding(8)
    }

    @ViewBuilder
    private func pillContainer<Content: View>(@ViewBuilder content: () -> Content) -> some View {
        content()
            .padding(.horizontal, 14)
            .padding(.vertical, 10)
            .background(
                RoundedRectangle(cornerRadius: 18, style: .continuous)
                    .fill(Color(nsColor: NSColor(white: 0.08, alpha: 0.92)))
            )
            .overlay(
                RoundedRectangle(cornerRadius: 18, style: .continuous)
                    .strokeBorder(.white.opacity(0.14), lineWidth: 1)
            )
            .shadow(color: .black.opacity(0.35), radius: 14, x: 0, y: 6)
    }
}

private struct WaveformBarsView: View {
    let levels: [Double]

    var body: some View {
        HStack(spacing: 3) {
            ForEach(Array(levels.enumerated()), id: \.offset) { _, level in
                Capsule(style: .continuous)
                    .fill(.white.opacity(0.92))
                    .frame(width: 3, height: max(4, min(22, 4 + 18 * level)))
                    .animation(.linear(duration: 0.06), value: level)
            }
        }
        .frame(height: 22)
    }
}

/// Non-activating, focus-safe floating overlay panel positioned near the active mouse screen.
@MainActor
final class FloatingPillWindow {
    let viewModel = FloatingPillViewModel()
    private let panel: NSPanel
    private let hostingView: NSHostingView<FloatingPillView>
    private var toastHideWorkItem: DispatchWorkItem?

    init() {
        let rootView = FloatingPillView(viewModel: viewModel)
        hostingView = NSHostingView(rootView: rootView)

        panel = NSPanel(
            contentRect: NSRect(x: 0, y: 0, width: 280, height: 56),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        panel.level = .floating
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle]
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.ignoresMouseEvents = true
        panel.hasShadow = false // SwiftUI view draws crisp rounded shadow
        panel.hidesOnDeactivate = false
        panel.contentView = hostingView
    }

    func prewarm() {
        hostingView.layoutSubtreeIfNeeded()
        panel.orderOut(nil)
    }

    func showWarming() {
        toastHideWorkItem?.cancel()
        viewModel.partialText = ""
        viewModel.speechActive = false
        viewModel.levels = [Double](repeating: 0.08, count: 14)
        viewModel.mode = .warming
        presentPanel()
    }

    func showRecording() {
        toastHideWorkItem?.cancel()
        viewModel.mode = .recording
        presentPanel()
    }

    func updateLevels(_ levels: [Double]) {
        viewModel.levels = levels
    }

    func updatePartialText(_ text: String) {
        viewModel.partialText = text
        resizeAndReposition()
    }

    func updateSpeechActive(_ active: Bool) {
        viewModel.speechActive = active
    }

    func showProcessing(_ label: String) {
        toastHideWorkItem?.cancel()
        viewModel.mode = .processing(label)
        presentPanel()
    }

    func showToast(_ message: String, isError: Bool = false, duration: TimeInterval = 2.6) {
        toastHideWorkItem?.cancel()
        viewModel.mode = .toast(message, isError: isError)
        presentPanel()

        let item = DispatchWorkItem { [weak self] in
            self?.hide()
        }
        toastHideWorkItem = item
        DispatchQueue.main.asyncAfter(deadline: .now() + duration, execute: item)
    }

    func hide() {
        toastHideWorkItem?.cancel()
        viewModel.mode = .hidden
        panel.orderOut(nil)
    }

    private func presentPanel() {
        resizeAndReposition()
        panel.orderFrontRegardless()
    }

    private func resizeAndReposition() {
        hostingView.layoutSubtreeIfNeeded()
        let fitting = hostingView.fittingSize
        let width = max(200, fitting.width)
        let height = max(48, fitting.height)

        let mouseLoc = NSEvent.mouseLocation
        let screen = NSScreen.screens.first { $0.frame.contains(mouseLoc) } ?? NSScreen.main ?? NSScreen.screens.first
        let frame = screen?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1280, height: 800)

        let x = frame.midX - (width / 2.0)
        let y = frame.minY + 34.0
        panel.setFrame(NSRect(x: x, y: y, width: width, height: height), display: true)
    }
}
