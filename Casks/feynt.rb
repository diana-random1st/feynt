cask "feynt" do
  version "0.10.10"
  sha256 "f306d9aba7661df9f153b3a62fefdc1c45de2c3c811ee8c8bbd34b7d8c1bfdff"

  url "https://github.com/diana-random1st/feynt/releases/download/v#{version}/Feynt-#{version}.dmg"
  name "Feynt"
  desc "Local LLM on Apple Silicon with DFlash 2 speculative decoding"
  homepage "https://github.com/diana-random1st/feynt"

  depends_on macos: :sonoma
  depends_on arch: :arm64

  app "Feynt.app"
  # The terminal agent: `feynt` in a project folder.
  binary "#{appdir}/Feynt.app/Contents/MacOS/feynt-cli", target: "feynt"

  # Models and the prefix cache live here; a plain uninstall would strip the
  # download too, which is not what someone reinstalling wants.
  zap trash: [
    "~/Library/Application Support/Feynt",
    "~/Library/Logs/Feynt",
    "~/Library/Preferences/com.random1st.feynt.plist",
  ]

  # Signed with a Developer ID and notarised by Apple. Both the app and the DMG
  # carry their own ticket, so the first launch needs no network round trip.
end
