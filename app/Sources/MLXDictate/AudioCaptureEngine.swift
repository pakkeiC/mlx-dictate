import AudioToolbox
import AVFoundation
import CoreAudio
import Foundation

struct CapturedAudioResult {
    let wavData: Data
    let durationMs: Double
    let hadSignal: Bool
}

enum AudioCaptureError: LocalizedError {
    case permissionDenied
    case invalidHardwareFormat
    case converterInitFailed

    var errorDescription: String? {
        switch self {
        case .permissionDenied:
            return "Microphone permission is required for dictation."
        case .invalidHardwareFormat:
            return "No active microphone input format is available."
        case .converterInitFailed:
            return "Failed to initialize 16 kHz mono audio converter."
        }
    }
}

/// Pre-warmed AVAudioEngine capture pipeline outputting 16 kHz mono Int16 PCM chunks.
final class AudioCaptureEngine {
    static let targetSampleRate: Double = 16_000
    private static let streamChunkBytes = 2048 * 2 // 2048 Int16 samples = 4096 bytes (~128 ms)
    private static let trailingSilenceMs = 250

    private let stateQueue = DispatchQueue(label: "com.local.mlxdictate.audio-capture")
    private var engine: AVAudioEngine?
    private var preparedDeviceID: AudioDeviceID?
    private var isCapturing = false

    private let levelMeter = AdaptiveLevelMeter()
    private var usingBluetoothMic = false
    private var captureReady = false
    private var consecutiveNonZeroFrames = 0
    private var captureStartTime: CFAbsoluteTime = 0
    private var sentFirstChunk = false
    private var hadSignal = false
    private var pendingStreamBytes = Data()
    private var allPCM16Data = Data()
    private var smoothedBars = [Double](repeating: 0.08, count: 14)

    var onPCMChunk: ((Data) -> Void)?
    var onLevelsUpdate: (([Double]) -> Void)?
    var onCaptureReady: (() -> Void)?
    var onError: ((Error) -> Void)?

    static func requestMicrophonePermission() async -> Bool {
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized:
            return true
        case .notDetermined:
            return await AVCaptureDevice.requestAccess(for: .audio)
        case .denied, .restricted:
            return false
        @unknown default:
            return false
        }
    }

    func prewarm() {
        stateQueue.async { [weak self] in
            guard let self, !self.isCapturing else { return }
            _ = self.prepareEngineLocked()
        }
    }

    func start() throws {
        var thrownError: Error?
        stateQueue.sync {
            do {
                try startLocked()
            } catch {
                thrownError = error
            }
        }
        if let thrownError {
            throw thrownError
        }
    }

    func stop(sendTrailingSilence: Bool = true) -> CapturedAudioResult {
        var result = CapturedAudioResult(wavData: Data(), durationMs: 0, hadSignal: false)
        stateQueue.sync {
            result = stopLocked(sendTrailingSilence: sendTrailingSilence)
        }
        prewarm()
        return result
    }

    /// Stops capture and waits for all queued main-queue `onPCMChunk` callbacks to flush in FIFO order.
    func stopAsync(sendTrailingSilence: Bool = true) async -> CapturedAudioResult {
        let result = stop(sendTrailingSilence: sendTrailingSilence)
        await withCheckedContinuation { continuation in
            DispatchQueue.main.async {
                continuation.resume()
            }
        }
        return result
    }

    private func prepareEngineLocked() -> (AVAudioEngine, AudioDeviceID?)? {
        let preferredBuiltIn = AudioRouteGuard.preferredBuiltInMicrophoneIfBluetoothAudioActive()
        let activeDevice = preferredBuiltIn ?? AudioRouteGuard.defaultInputDeviceID()

        if let existing = engine, preparedDeviceID == activeDevice {
            return (existing, activeDevice)
        }

        engine?.stop()
        let newEngine = AVAudioEngine()
        let inputNode = newEngine.inputNode

        if let targetID = preferredBuiltIn, let audioUnit = inputNode.audioUnit {
            var devID = targetID
            let status = AudioUnitSetProperty(
                audioUnit,
                kAudioOutputUnitProperty_CurrentDevice,
                kAudioUnitScope_Global,
                0,
                &devID,
                UInt32(MemoryLayout<AudioDeviceID>.size)
            )
            if status != noErr {
                NSLog("MLXDictate: failed to bind built-in mic AudioDeviceID %u (status %d)", targetID, status)
            }
        }

        newEngine.prepare()
        engine = newEngine
        preparedDeviceID = activeDevice
        return (newEngine, activeDevice)
    }

    private func startLocked() throws {
        guard !isCapturing else { return }
        guard let (activeEngine, activeDevice) = prepareEngineLocked() else {
            throw AudioCaptureError.invalidHardwareFormat
        }

        let inputNode = activeEngine.inputNode
        let hwFormat = inputNode.outputFormat(forBus: 0)
        guard hwFormat.sampleRate > 0, hwFormat.channelCount > 0 else {
            engine = nil
            preparedDeviceID = nil
            throw AudioCaptureError.invalidHardwareFormat
        }

        guard let targetFormat = AVAudioFormat(
            commonFormat: .pcmFormatInt16,
            sampleRate: Self.targetSampleRate,
            channels: 1,
            interleaved: true
        ), let converter = AVAudioConverter(from: hwFormat, to: targetFormat) else {
            throw AudioCaptureError.converterInitFailed
        }

        levelMeter.reset()
        smoothedBars = [Double](repeating: 0.08, count: 14)
        usingBluetoothMic = activeDevice.map { AudioRouteGuard.isBluetoothDevice($0) } ?? false
        captureReady = !usingBluetoothMic
        consecutiveNonZeroFrames = 0
        captureStartTime = CFAbsoluteTimeGetCurrent()
        sentFirstChunk = false
        hadSignal = false
        pendingStreamBytes.removeAll(keepingCapacity: true)
        allPCM16Data.removeAll(keepingCapacity: true)

        inputNode.removeTap(onBus: 0)
        let tapFrameCount: AVAudioFrameCount = 1024
        inputNode.installTap(onBus: 0, bufferSize: tapFrameCount, format: hwFormat) { [weak self] buffer, _ in
            self?.processTapBuffer(buffer, hwFormat: hwFormat, targetFormat: targetFormat, converter: converter)
        }

        do {
            try activeEngine.start()
            isCapturing = true
            if !usingBluetoothMic {
                DispatchQueue.main.async { [weak self] in
                    self?.onCaptureReady?()
                }
            }
        } catch {
            inputNode.removeTap(onBus: 0)
            activeEngine.stop()
            engine = nil
            preparedDeviceID = nil
            throw error
        }
    }

    private func processTapBuffer(
        _ buffer: AVAudioPCMBuffer,
        hwFormat: AVAudioFormat,
        targetFormat: AVAudioFormat,
        converter: AVAudioConverter
    ) {
        stateQueue.async { [weak self] in
            guard let self, self.isCapturing, buffer.frameLength > 0 else { return }

            let ratio = Self.targetSampleRate / hwFormat.sampleRate
            let outCapacity = AVAudioFrameCount(max(1, ceil(Double(buffer.frameLength) * ratio) + 64))
            guard let outBuffer = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: outCapacity) else {
                return
            }

            var consumed = false
            var convError: NSError?
            let status = converter.convert(to: outBuffer, error: &convError) { _, outStatus in
                if consumed {
                    outStatus.pointee = .noDataNow
                    return nil
                }
                consumed = true
                outStatus.pointee = .haveData
                return buffer
            }

            if status == .error, let convError {
                DispatchQueue.main.async { [weak self] in
                    self?.onError?(convError)
                }
                return
            }

            let frames = Int(outBuffer.frameLength)
            guard frames > 0, let channelPtr = outBuffer.int16ChannelData?[0] else { return }

            var sumSquares = 0.0
            var hasNonZero = false
            for i in 0..<frames {
                let sample = Int(channelPtr[i])
                if sample != 0 {
                    hasNonZero = true
                }
                let norm = Double(sample) / 32768.0
                sumSquares += norm * norm
            }
            let rms = sqrt(sumSquares / Double(frames))
            if rms >= 0.003 {
                self.hadSignal = true
            }

            if !self.captureReady {
                if hasNonZero {
                    self.consecutiveNonZeroFrames += 1
                } else {
                    self.consecutiveNonZeroFrames = 0
                }
                let elapsedMs = (CFAbsoluteTimeGetCurrent() - self.captureStartTime) * 1000.0
                if self.consecutiveNonZeroFrames >= 2 || elapsedMs >= 750.0 {
                    self.captureReady = true
                    DispatchQueue.main.async { [weak self] in
                        self?.onCaptureReady?()
                    }
                }
            }

            let dt = Double(frames) / Self.targetSampleRate
            let level = self.levelMeter.sample(rms: rms, dt: dt)
            self.updateBars(level: level)

            let byteCount = frames * 2
            let chunkBytes = Data(bytes: channelPtr, count: byteCount)
            self.allPCM16Data.append(chunkBytes)
            self.pendingStreamBytes.append(chunkBytes)

            if !self.sentFirstChunk {
                self.sentFirstChunk = true
                let firstPayload = self.pendingStreamBytes
                self.pendingStreamBytes.removeAll(keepingCapacity: true)
                DispatchQueue.main.async { [weak self] in
                    self?.onPCMChunk?(firstPayload)
                }
            } else {
                while self.pendingStreamBytes.count >= Self.streamChunkBytes {
                    let slice = Data(self.pendingStreamBytes.prefix(Self.streamChunkBytes))
                    self.pendingStreamBytes.removeFirst(Self.streamChunkBytes)
                    DispatchQueue.main.async { [weak self] in
                        self?.onPCMChunk?(slice)
                    }
                }
            }
        }
    }

    private func updateBars(level: Double) {
        let count = smoothedBars.count
        let phase = CFAbsoluteTimeGetCurrent() * 9.0
        for idx in 0..<count {
            let centerBias = 1.0 - 0.35 * abs(Double(idx) - Double(count - 1) / 2.0) / Double(count / 2)
            let shimmer = 0.85 + 0.15 * sin(phase - Double(idx) * 0.7)
            let target = max(0.08, min(1.0, level * centerBias * shimmer))
            smoothedBars[idx] = smoothedBars[idx] * 0.45 + target * 0.55
        }
        let snapshot = smoothedBars
        DispatchQueue.main.async { [weak self] in
            self?.onLevelsUpdate?(snapshot)
        }
    }

    private func stopLocked(sendTrailingSilence: Bool) -> CapturedAudioResult {
        guard isCapturing else {
            return CapturedAudioResult(wavData: Data(), durationMs: 0, hadSignal: false)
        }
        isCapturing = false

        if let engine {
            engine.inputNode.removeTap(onBus: 0)
            engine.stop()
        }

        if !pendingStreamBytes.isEmpty {
            let tail = pendingStreamBytes
            pendingStreamBytes.removeAll(keepingCapacity: true)
            DispatchQueue.main.async { [weak self] in
                self?.onPCMChunk?(tail)
            }
        }

        if sendTrailingSilence {
            let padSamples = Int(Self.targetSampleRate) * Self.trailingSilenceMs / 1000
            let silence = Data(count: padSamples * 2)
            allPCM16Data.append(silence)
            DispatchQueue.main.async { [weak self] in
                self?.onPCMChunk?(silence)
            }
        }

        let totalSamples = allPCM16Data.count / 2
        let durationMs = (Double(totalSamples) / Self.targetSampleRate) * 1000.0
        let wav = Self.buildWAVData(pcm16Mono: allPCM16Data, sampleRate: UInt32(Self.targetSampleRate))
        let signal = hadSignal
        allPCM16Data.removeAll(keepingCapacity: false)

        return CapturedAudioResult(wavData: wav, durationMs: durationMs, hadSignal: signal)
    }

    static func buildWAVData(pcm16Mono: Data, sampleRate: UInt32 = 16_000) -> Data {
        var header = Data()
        let dataSize = UInt32(pcm16Mono.count)
        let chunkSize = 36 + dataSize
        let numChannels: UInt16 = 1
        let bitsPerSample: UInt16 = 16
        let byteRate = sampleRate * UInt32(numChannels) * UInt32(bitsPerSample / 8)
        let blockAlign = numChannels * (bitsPerSample / 8)

        header.append("RIFF".data(using: .ascii)!)
        header.append(littleEndianBytes(chunkSize))
        header.append("WAVE".data(using: .ascii)!)
        header.append("fmt ".data(using: .ascii)!)
        header.append(littleEndianBytes(UInt32(16)))
        header.append(littleEndianBytes(UInt16(1)))
        header.append(littleEndianBytes(numChannels))
        header.append(littleEndianBytes(sampleRate))
        header.append(littleEndianBytes(byteRate))
        header.append(littleEndianBytes(blockAlign))
        header.append(littleEndianBytes(bitsPerSample))
        header.append("data".data(using: .ascii)!)
        header.append(littleEndianBytes(dataSize))
        header.append(pcm16Mono)
        return header
    }

    private static func littleEndianBytes<T: FixedWidthInteger>(_ value: T) -> Data {
        var le = value.littleEndian
        return Data(bytes: &le, count: MemoryLayout<T>.size)
    }
}
