import Foundation

/// Port of ChatGPT's `TDKe` adaptive-noise-floor level meter:
/// Tracks the 20th-percentile ambient dB floor over a 3-second rolling window with
/// asymmetric smoothing (3s attack / 0.5s release), yielding a smooth perceptual level in [0, 1].
final class AdaptiveLevelMeter {
    private struct Sample {
        let time: Double
        let decibels: Double
    }

    private var samples: [Sample] = []
    private var time: Double = 0
    private var lastEstimate: Double = 0
    private var attenuation: Double = 0
    private var filteredPower: Double = 0

    func reset() {
        samples.removeAll(keepingCapacity: true)
        time = 0
        lastEstimate = 0
        attenuation = 0
        filteredPower = 0
    }

    func sample(rms: Double, dt: Double) -> Double {
        guard rms.isFinite, rms >= 0, dt > 0 else { return 0 }
        time += dt
        let db = rms > 0 ? max(-160.0, 20.0 * log10(rms)) : -160.0
        updateBackground(db)

        let normalizedPower = rms == 0 ? 0.0 : pow(10.0, (db - attenuation) / 13.0)
        let alpha = 1.0 - pow(0.85, dt / 0.01)
        filteredPower += (normalizedPower - filteredPower) * alpha
        let clamped = min(1.0, max(0.0, 64.0 * filteredPower))
        return pow(clamped, 0.65)
    }

    private func updateBackground(_ decibels: Double) {
        let elapsed = time - lastEstimate
        guard elapsed >= 0.05 else { return }
        lastEstimate = time

        samples.removeAll { time - $0.time > 3.0 }
        samples.append(Sample(time: time, decibels: decibels))
        if samples.count > 60 {
            samples.removeFirst(samples.count - 60)
        }

        guard let first = samples.first, time - first.time >= 1.0 else { return }
        let sorted = samples.map(\.decibels).sorted()
        let p20 = sorted[sorted.count / 5]
        let target = min(6.5, max(0.0, p20 + 35.0))
        let tau = target > attenuation ? 3.0 : 0.5
        let step = 1.0 - exp(-min(elapsed, 0.1) / tau)
        attenuation += (target - attenuation) * step
    }
}
