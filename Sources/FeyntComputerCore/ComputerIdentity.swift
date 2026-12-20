/// The name the user sees for the computer-use assistant: on the overlay pointer, in errors
/// and in the system prompt. The host sets it once before the first task ("Feynt" in
/// Feynt.app, "Diana" in Diana.app).
public enum ComputerIdentity {
    nonisolated(unsafe) public static var name = "Feynt"
}
