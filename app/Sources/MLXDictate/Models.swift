import Foundation

enum DictationState: Equatable {
    case loadingModels(String)
    case idle
    case warmingMic
    case recording
    case processing(String)
    case error(String)

    var isActiveRecording: Bool {
        switch self {
        case .warmingMic, .recording:
            return true
        default:
            return false
        }
    }
}

struct DaemonHealth: Codable {
    let status: String
    let detail: String
    let asrModel: String
    let cleanupModel: String
    let asrLoaded: Bool
    let cleanupLoaded: Bool
    let vadLoaded: Bool

    enum CodingKeys: String, CodingKey {
        case status
        case detail
        case asrModel = "asr_model"
        case cleanupModel = "cleanup_model"
        case asrLoaded = "asr_loaded"
        case cleanupLoaded = "cleanup_loaded"
        case vadLoaded = "vad_loaded"
    }
}

struct DaemonConfig: Codable, Equatable {
    var host: String
    var port: Int
    var asrModel: String
    var cleanupModel: String
    var cleanupEnabled: Bool
    var language: String
    var vadThreshold: Double
    var vadPrefixPaddingMs: Int
    var vadSilenceDurationMs: Int
    var maxUtteranceDurationMs: Int
    var trailingSilencePadMs: Int
    var rmsSilenceFloor: Double
    var saveRecordings: Bool
    var maxHistoryItems: Int

    enum CodingKeys: String, CodingKey {
        case host
        case port
        case asrModel = "asr_model"
        case cleanupModel = "cleanup_model"
        case cleanupEnabled = "cleanup_enabled"
        case language
        case vadThreshold = "vad_threshold"
        case vadPrefixPaddingMs = "vad_prefix_padding_ms"
        case vadSilenceDurationMs = "vad_silence_duration_ms"
        case maxUtteranceDurationMs = "max_utterance_duration_ms"
        case trailingSilencePadMs = "trailing_silence_pad_ms"
        case rmsSilenceFloor = "rms_silence_floor"
        case saveRecordings = "save_recordings"
        case maxHistoryItems = "max_history_items"
    }

    static let defaultLocal = DaemonConfig(
        host: "127.0.0.1",
        port: 18421,
        asrModel: "mlx-community/Qwen3-ASR-1.7B-8bit",
        cleanupModel: "mlx-community/Qwen3-4B-Instruct-2507-4bit",
        cleanupEnabled: true,
        language: "auto",
        vadThreshold: 0.5,
        vadPrefixPaddingMs: 300,
        vadSilenceDurationMs: 500,
        maxUtteranceDurationMs: 25000,
        trailingSilencePadMs: 250,
        rmsSilenceFloor: 0.003,
        saveRecordings: true,
        maxHistoryItems: 50
    )
}

struct ConfigUpdatePayload: Encodable {
    var asrModel: String?
    var cleanupEnabled: Bool?
    var language: String?

    enum CodingKeys: String, CodingKey {
        case asrModel = "asr_model"
        case cleanupEnabled = "cleanup_enabled"
        case language
    }
}

struct HistoryItem: Codable, Identifiable {
    let id: String
    let createdAtMs: Int64
    let durationMs: Double?
    let rawText: String?
    let text: String
    let asrMs: Double?
    let cleanupMs: Double?
    let language: String?

    enum CodingKeys: String, CodingKey {
        case id
        case createdAtMs = "created_at_ms"
        case durationMs = "duration_ms"
        case rawText = "raw_text"
        case text
        case asrMs = "asr_ms"
        case cleanupMs = "cleanup_ms"
        case language
    }
}

struct HistoryResponse: Codable {
    let items: [HistoryItem]
}

struct FinalTimings: Codable {
    let durationMs: Double?
    let asrMs: Double?
    let cleanupMs: Double?
    let totalFinishMs: Double?

    enum CodingKeys: String, CodingKey {
        case durationMs = "duration_ms"
        case asrMs = "asr_ms"
        case cleanupMs = "cleanup_ms"
        case totalFinishMs = "total_finish_ms"
    }
}

struct FinalTranscript: Codable {
    let rawText: String
    let text: String
    let timings: FinalTimings?
    let recordingId: String?

    enum CodingKeys: String, CodingKey {
        case rawText = "raw_text"
        case text
        case timings
        case recordingId = "recording_id"
    }
}
