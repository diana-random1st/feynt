cask "feynt" do
  version "0.11.5"
  sha256 "7de63953c5c742d003dd171c3ad303a753eaa01458f1edb37f89f0d5d4099be2"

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
