import SwiftUI

// MARK: - Colour helpers

/// Rainbow stops starting at `phase` (0...1); the last stop equals the first so the
/// gradient wraps seamlessly while the phase animates.
func rainbowColors(phase: Double, saturation: Double = 0.85, brightness: Double = 1.0,
                   opacity: Double = 1, steps: Int = 8) -> [Color] {
    (0...steps).map { i in
        let hue = (phase + Double(i) / Double(steps)).truncatingRemainder(dividingBy: 1)
        return Color(hue: hue, saturation: saturation, brightness: brightness).opacity(opacity)
    }
}

func formatDuration(_ seconds: TimeInterval) -> String {
    let s = Int(seconds.rounded())
    let (h, m, sec) = (s / 3600, (s % 3600) / 60, s % 60)
    return h > 0 ? String(format: "%d:%02d:%02d", h, m, sec) : String(format: "%d:%02d", m, sec)
}

// MARK: - Progress bar

/// Rainbow-filled bar that crossfades to dark grey once the video is complete.
struct RainbowBar: View {
    let fraction: Double
    let finished: Bool
    let paused: Bool
    let frozenAt: Date?

    @Environment(\.colorScheme) private var scheme
    @State private var grey: Double = 0

    var body: some View {
        GeometryReader { geo in
            let w = geo.size.width
            let fillW = max(0, min(1, fraction)) * w
            ZStack(alignment: .leading) {
                Capsule().fill(Color.primary.opacity(scheme == .dark ? 0.16 : 0.10))
                TimelineView(.animation(paused: paused)) { tl in
                    let date = frozenAt ?? tl.date
                    let phase = (date.timeIntervalSinceReferenceDate * 0.16)
                        .truncatingRemainder(dividingBy: 1)
                    let shimmer = (date.timeIntervalSinceReferenceDate * 0.55)
                        .truncatingRemainder(dividingBy: 1.6) - 0.3
                    ZStack(alignment: .leading) {
                        LinearGradient(
                            colors: rainbowColors(phase: phase, saturation: paused ? 0.30 : 0.85),
                            startPoint: .leading, endPoint: .trailing)
                            .opacity(1 - grey)
                        Color(white: scheme == .dark ? 0.38 : 0.30).opacity(grey)
                        LinearGradient(
                            colors: [.clear, .white.opacity(0.45), .clear],
                            startPoint: .leading, endPoint: .trailing)
                            .frame(width: w * 0.22)
                            .offset(x: w * shimmer)
                            .opacity((1 - grey) * (paused ? 0 : 1))
                    }
                    .frame(width: w)
                }
                .mask(alignment: .leading) { Rectangle().frame(width: fillW) }
                .clipShape(Capsule())
                .animation(.easeOut(duration: 0.4), value: fillW)
            }
        }
        .frame(height: 14)
        .onAppear { grey = finished ? 1 : 0 }
        .onChange(of: finished) { _, done in
            withAnimation(.easeInOut(duration: 1.4)) { grey = done ? 1 : 0 }
        }
    }
}

// MARK: - Hover ripple

struct Ripple: Identifiable {
    let id = UUID()
    let origin: CGPoint
    let start: Date
    let hue: Double
}

/// Expanding rainbow rings and a soft glow drawn from each hover point.
struct RippleLayer: View {
    let ripples: [Ripple]
    let scale: CGFloat
    private let life = 1.7

    var body: some View {
        TimelineView(.animation) { tl in
            Canvas { ctx, _ in
                for r in ripples {
                    let t = tl.date.timeIntervalSince(r.start)
                    guard t >= 0, t < life else { continue }
                    let p = t / life
                    let eased = 1 - pow(1 - p, 3)
                    let radius = (14 + 190 * eased) * scale
                    let alpha = pow(1 - p, 1.5)
                    let rect = CGRect(x: r.origin.x - radius, y: r.origin.y - radius,
                                      width: radius * 2, height: radius * 2)
                    let circle = Path(ellipseIn: rect)
                    ctx.fill(circle, with: .radialGradient(
                        Gradient(colors: [
                            Color(hue: r.hue, saturation: 0.8, brightness: 1).opacity(0),
                            Color(hue: (r.hue + 0.2).truncatingRemainder(dividingBy: 1),
                                  saturation: 0.8, brightness: 1).opacity(0.30 * alpha),
                        ]),
                        center: r.origin, startRadius: 0, endRadius: radius))
                    ctx.stroke(circle, with: .conicGradient(
                        Gradient(colors: rainbowColors(phase: r.hue, opacity: alpha)),
                        center: r.origin, angle: .degrees(p * 200)),
                        lineWidth: (3.5 * (1 - p) + 0.8) * scale)
                }
            }
        }
        .allowsHitTesting(false)
    }
}

// MARK: - Controls

struct PillButtonStyle: ButtonStyle {
    enum Role { case normal, destructive }
    let role: Role
    @Environment(\.isEnabled) private var enabled
    @Environment(\.colorScheme) private var scheme
    @State private var hovering = false

    func makeBody(configuration: Configuration) -> some View {
        let tint: Color = role == .destructive ? .red : .primary
        configuration.label
            .font(.system(size: 13, weight: .semibold))
            .foregroundStyle(role == .destructive ? Color.red : Color.primary)
            .frame(maxWidth: .infinity, minHeight: 32)
            .background(
                Capsule().fill(tint.opacity(configuration.isPressed ? 0.28 : (hovering ? 0.20 : 0.11)))
            )
            .overlay(Capsule().strokeBorder(tint.opacity(hovering ? 0.35 : 0.15), lineWidth: 1))
            .opacity(enabled ? 1 : 0.35)
            .scaleEffect(configuration.isPressed ? 0.97 : 1)
            .animation(.easeOut(duration: 0.12), value: hovering)
            .onHover { hovering = $0 }
    }
}

struct StatBlock: View {
    let label: String
    let value: String
    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label.uppercased())
                .font(.system(size: 9.5, weight: .semibold))
                .tracking(0.8)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.system(size: 21, weight: .semibold, design: .rounded))
                .monospacedDigit()
                .lineLimit(1)
                .minimumScaleFactor(0.6)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

// MARK: - Panel

/// The whole notification. It is laid out at a fixed design size and scaled
/// proportionally to the window, so it stays crisp and balanced at any width.
struct PanelView: View {
    @ObservedObject var model: RunModel
    var autoRipple = false

    static let designSize = CGSize(width: 380, height: 232)

    @Environment(\.colorScheme) private var scheme
    @State private var ripples: [Ripple] = []
    @State private var lastSpawn = (time: Date.distantPast, point: CGPoint.zero)

    var body: some View {
        GeometryReader { geo in
            let s = geo.size.width / Self.designSize.width
            let shape = RoundedRectangle(cornerRadius: 22 * s, style: .continuous)
            ZStack(alignment: .topLeading) {
                content
                    .frame(width: Self.designSize.width, height: Self.designSize.height)
                    .scaleEffect(s, anchor: .topLeading)
                RippleLayer(ripples: ripples, scale: s)
            }
            .frame(width: geo.size.width, height: geo.size.height, alignment: .topLeading)
            .background(.regularMaterial, in: shape)
            .clipShape(shape)
            .overlay(shape.strokeBorder(Color.primary.opacity(scheme == .dark ? 0.18 : 0.10), lineWidth: 1))
            .contentShape(shape)
            .onContinuousHover { phase in
                if case .active(let p) = phase { spawn(at: p) }
            }
            .onReceive(Timer.publish(every: 0.5, on: .main, in: .common).autoconnect()) { _ in
                let now = Date()
                ripples.removeAll { now.timeIntervalSince($0.start) > 2 }
            }
            .onAppear {
                if autoRipple {
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.4) {
                        spawn(at: CGPoint(x: geo.size.width * 0.35, y: geo.size.height * 0.55), force: true)
                        DispatchQueue.main.asyncAfter(deadline: .now() + 0.35) {
                            spawn(at: CGPoint(x: geo.size.width * 0.62, y: geo.size.height * 0.4), force: true)
                        }
                    }
                }
            }
        }
    }

    private func spawn(at point: CGPoint, force: Bool = false) {
        let now = Date()
        let moved = hypot(point.x - lastSpawn.point.x, point.y - lastSpawn.point.y)
        guard force || (now.timeIntervalSince(lastSpawn.time) > 0.16 && moved > 22) else { return }
        lastSpawn = (now, point)
        let hue = (now.timeIntervalSinceReferenceDate * 0.2).truncatingRemainder(dividingBy: 1)
        ripples.append(Ripple(origin: point, start: now, hue: hue))
        if ripples.count > 12 { ripples.removeFirst(ripples.count - 12) }
    }

    // MARK: Content

    private var title: String {
        switch model.snap.state {
        case "complete": return "All episodes done"
        case "cancelled": return "Cancelled"
        case "failed": return "Stopped by an error"
        case "stopped": return "Stopped"
        default:
            if model.cancelling { return "Cancelling…" }
            return model.paused ? "Paused" : "Compressing SAO Abridged"
        }
    }

    private var subtitle: String {
        let s = model.snap
        if s.state == "complete" { return "\(s.completed) of \(s.total) compressed" }
        if s.episode.isEmpty { return "Starting…" }
        var parts = [s.episode]
        if !s.stage.isEmpty { parts.append(s.stage) }
        if !s.detail.isEmpty && !model.paused { parts.append(s.detail) }
        return parts.joined(separator: " · ")
    }

    private var content: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 12) {
                ZStack {
                    Circle().fill(model.videoFinished || model.paused
                                  ? AnyShapeStyle(Color.primary.opacity(0.14))
                                  : AnyShapeStyle(AngularGradient(
                                      colors: rainbowColors(phase: 0, saturation: 0.75), center: .center)))
                    Image(systemName: model.snap.state == "complete" ? "checkmark"
                          : model.paused ? "pause.fill" : "film.stack")
                        .font(.system(size: 15, weight: .semibold))
                        .foregroundStyle(model.videoFinished || model.paused ? Color.primary : Color.white)
                }
                .frame(width: 36, height: 36)
                VStack(alignment: .leading, spacing: 2) {
                    Text(title).font(.system(size: 15, weight: .semibold)).lineLimit(1)
                    Text(subtitle).font(.system(size: 12)).foregroundStyle(.secondary)
                        .lineLimit(1).truncationMode(.middle)
                }
                Spacer(minLength: 0)
            }

            VStack(spacing: 6) {
                RainbowBar(fraction: model.snap.fraction, finished: model.videoFinished,
                           paused: model.paused, frozenAt: model.pausedAt)
                HStack {
                    Text(model.paused ? "Paused" : (model.videoFinished ? "Complete" : "This video"))
                        .font(.system(size: 11)).foregroundStyle(.secondary)
                    Spacer()
                    Text("\(Int((model.snap.fraction * 100).rounded()))%")
                        .font(.system(size: 11, weight: .semibold)).monospacedDigit()
                        .foregroundStyle(.secondary)
                }
            }

            TimelineView(.periodic(from: .now, by: 1)) { tl in
                HStack(alignment: .top, spacing: 12) {
                    StatBlock(label: "Elapsed", value: formatDuration(model.elapsed(at: tl.date)))
                    StatBlock(label: "Remaining", value: remainingText(at: tl.date))
                    StatBlock(label: "Episodes", value: "\(model.snap.completed)/\(model.snap.total)")
                }
            }

            HStack(spacing: 10) {
                Button(model.paused ? "Resume" : "Pause") {
                    model.paused ? model.resume() : model.pause()
                }
                .buttonStyle(PillButtonStyle(role: .normal))
                .disabled(!(model.isActive || model.paused))
                Button("Cancel") { model.cancel() }
                    .buttonStyle(PillButtonStyle(role: .destructive))
                    .disabled(!(model.isActive || model.paused))
            }
        }
        .padding(20)
    }

    private func remainingText(at now: Date) -> String {
        if model.isTerminal { return "—" }
        if let r = model.remaining(at: now) { return "~" + formatDuration(r) }
        return model.videoFinished ? "—" : "estimating"
    }
}
