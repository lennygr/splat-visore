import SwiftUI

/// v16: tema scuro fisso (mockup approvato).
enum Theme {
    static let background = Color(hex: 0x0B0E13)
    static let surface = Color(hex: 0x151A22)
    static let border = Color(hex: 0x222A35)
    static let text = Color(hex: 0xEEF2F7)
    static let secondary = Color(hex: 0x9AA6B5)
    static let accent = Color(hex: 0x6CC3FF)
    static let onAccent = Color(hex: 0x04121F)
    static let new = Color(hex: 0xFFB547)
    static let ok = Color(hex: 0x5FD39A)
    static let destructive = Color(hex: 0xFF8A8A)
    static let corner: CGFloat = 16
    static let largeCorner: CGFloat = 18
}

extension Color {
    init(hex: UInt32) {
        self.init(.sRGB,
                  red: Double((hex >> 16) & 0xFF) / 255,
                  green: Double((hex >> 8) & 0xFF) / 255,
                  blue: Double(hex & 0xFF) / 255,
                  opacity: 1)
    }
}

/// Riquadro: superficie con bordo sottile.
struct Card<Content: View>: View {
    var padding: CGFloat = 16
    @ViewBuilder var content: Content

    var body: some View {
        content
            .padding(padding)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Theme.surface, in: RoundedRectangle(cornerRadius: Theme.corner, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: Theme.corner, style: .continuous).stroke(Theme.border, lineWidth: 1))
    }
}

/// Pulsante principale (accento) e bordato.
struct PrimaryButtonStyle: ButtonStyle {
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.headline)
            .foregroundStyle(Theme.onAccent)
            .frame(maxWidth: .infinity, minHeight: 52)
            .background(Theme.accent.opacity(isEnabled ? (configuration.isPressed ? 0.8 : 1) : 0.35),
                        in: RoundedRectangle(cornerRadius: Theme.corner, style: .continuous))
    }
}

struct OutlineButtonStyle: ButtonStyle {
    var color: Color = Theme.accent

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.headline)
            .foregroundStyle(color)
            .frame(maxWidth: .infinity, minHeight: 48)
            .background(configuration.isPressed ? Theme.surface : Color.clear,
                        in: RoundedRectangle(cornerRadius: Theme.corner, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: Theme.corner, style: .continuous).stroke(Theme.border, lineWidth: 1))
    }
}

/// Etichetta piccola su sfondo (tipo di scena, "NUOVO").
struct BadgeLabel: View {
    let text: String
    var color: Color = Theme.text
    var background: Color = Color.black.opacity(0.55)

    var body: some View {
        Text(text)
            .font(.caption2.weight(.bold))
            .foregroundStyle(color)
            .padding(.horizontal, 8)
            .padding(.vertical, 4)
            .background(background, in: Capsule())
    }
}

/// Testo di una durata: "12 s", "3 min", "1 h 5 min".
func durationText(_ seconds: Double) -> String {
    let s = max(0, Int(seconds.rounded()))
    if s < 60 { return "\(s) s" }
    let minutes = Int((Double(s) / 60).rounded())
    if minutes < 60 { return "\(minutes) min" }
    return "\(minutes / 60) h \(minutes % 60) min"
}
