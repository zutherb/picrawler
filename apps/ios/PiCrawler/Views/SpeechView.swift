import AVFoundation
import SwiftUI

/// An archived utterance of the speech sensor (services/web/utterances.py).
struct Utterance: Identifiable {
    struct Mic: Identifiable { let id: String; let text: String; let conf, snr: Double? }
    let id: String
    let time: Date?
    let text: String
    let meta: String
    let mic: String?
    let mics: [Mic]
    let tracks: [String]          // microphones with an audio track
    let choice: String            // "auto · they differ"
    var verdict: String?
    var labelText: String?
    var labelBy: String

    init?(_ json: JSON) {
        guard let id = json["id"].string else { return nil }
        self.id = id
        time = json["ts"].date
        text = json["text"].string ?? ""
        mic = json["mic"].string
        mics = json["mics"].array.compactMap { m in
            m["mic"].string.map { Mic(id: $0, text: m["text"].string ?? "", conf: m["conf"].double, snr: m["snr_db"].double) }
        }
        tracks = json["audio"].strings
        let mode = json["mode"].string ?? "auto"
        choice = (mode == "auto" ? "auto" : "forced: \(mode)") + (json["agree"].bool == true ? " · all agreed" : " · they differ")
        meta = [time.map(Fmt.dateTime), json["duration_s"].double.map { Fmt.number($0, 1, " s") },
                json["peak_db"].double.map { "peak \(Fmt.number($0)) dBFS" }, json["asr"].string].compactMap { $0 }.joined(separator: " · ")
        verdict = nil; labelText = nil; labelBy = ""
        set(label: json["label"])
    }

    mutating func set(label: JSON) {
        verdict = label["verdict"].string
        labelText = label["text"].string
        labelBy = label["user"].string ?? ""
    }

    /// What was really said, if the label tells; "" for noise.
    var truth: String? {
        switch verdict {
        case nil, "unclear": return nil
        case "noise": return ""
        default: return Self.norm(labelText ?? "")
        }
    }

    static func norm(_ text: String) -> String {
        text.lowercased().filter { !".,!?;:".contains($0) }.split(whereSeparator: \.isWhitespace).joined(separator: " ")
    }
}

/// Plays one recording at a time.
@MainActor
@Observable
final class ClipPlayer: NSObject, AVAudioPlayerDelegate {
    private(set) var playing: String?
    @ObservationIgnored private var player: AVAudioPlayer?

    func play(_ data: Data, key: String) throws {
        try AVAudioSession.sharedInstance().setCategory(.playback)      // audible with the mute switch on
        let player = try AVAudioPlayer(data: data)
        player.delegate = self
        player.play()
        self.player = player
        playing = key
    }

    func stop() {
        player?.stop()
        player = nil
        playing = nil
    }

    nonisolated func audioPlayerDidFinishPlaying(_ player: AVAudioPlayer, successfully flag: Bool) {
        let finished = ObjectIdentifier(player)
        Task { @MainActor in if self.player.map(ObjectIdentifier.init) == finished { self.stop() } }
    }
}

/// Microphones, and the archive to listen to and label for training.
struct SpeechView: View {
    @EnvironmentObject var model: AppModel
    @State private var filter = "unlabeled"
    @State private var items: [Utterance] = []
    @State private var drafts: [String: String] = [:]
    @State private var total = 0
    @State private var labeled = 0
    @State private var offset = 0
    @State private var matching = 0
    @State private var notice = ""
    @State private var loaded = false
    @State private var clip = ClipPlayer()
    @State private var deleting: Utterance?
    @State private var share: ShareItem?

    private static let page = 50

    var body: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(spacing: 14) {
                    MicrophonePanel()
                    header
                    ForEach($items) { $item in
                        UtteranceCard(item: item, draft: draft(for: item), clip: clip,
                                      play: { mic in Task { await play(item, mic: mic) } },
                                      save: { verdict in Task { await save(item, verdict, proxy) } },
                                      share: { Task { await shareWAV(item) } },
                                      delete: { deleting = item })
                        .id(item.id)
                    }
                    if offset < matching { Button("Load more") { Task { await load(append: true) } }.buttonStyle(OutlineButtonStyle()) }
                }
                .padding(14)
                .frame(maxWidth: 1000).frame(maxWidth: .infinity)
            }
            .scrollDismissesKeyboard(.interactively)
        }
        .refreshable { await load() }
        .task(id: filter) { await load() }
        .onDisappear { clip.stop() }
        .sheet(item: $share) { ShareSheet(item: $0) }
        .confirmationDialog("Delete the recording from \(deleting?.time.map(Fmt.dateTime) ?? "?")?", isPresented: Binding(shows: $deleting),
                            titleVisibility: .visible, presenting: deleting) { item in
            Button("Delete", role: .destructive) { deleting = nil; Task { await delete(item) } }
            Button("Cancel", role: .cancel) { deleting = nil }
        }
    }

    private var header: some View {
        Panel {
            PanelHeader("Speech") {
                Text(verbatim: "\(total) recordings · \(labeled) labeled").font(.system(size: 11, design: .monospaced)).foregroundStyle(Theme.muted)
            }
            FlowLayout(spacing: 8) {
                ForEach(["unlabeled", "labeled", "all"], id: \.self) { name in
                    Button(name.capitalized) { filter = name }.buttonStyle(SmallButtonStyle(selected: filter == name))
                }
                Button("Export labeled") { Task { await exportAll() } }.buttonStyle(SmallButtonStyle()).disabled(labeled == 0)
            }
            if !notice.isEmpty { Note(notice) }
            if loaded, items.isEmpty { Note(filter == "unlabeled" && total > 0 ? "Everything is labeled." : "No recordings.") }
            Note("Listen, fix the transcript if needed, then Save: the next one plays. Noise = no speech or the robot's own voice, Unclear = speech nobody understands.")
        }
    }

    private func draft(for item: Utterance) -> Binding<String> {
        Binding(get: { drafts[item.id] ?? Self.known(item) }, set: { drafts[item.id] = $0 })
    }

    private static func known(_ item: Utterance) -> String {
        if let text = item.labelText, !text.isEmpty { return text }
        return item.text
    }

    private func load(append: Bool = false) async {
        let from = append ? offset : 0
        await model.run("Speech") { client in
            let data = try await client.get("api/utterances", ["filter": filter, "offset": "\(from)", "limit": "\(Self.page)"])
            let page = data["items"].array.compactMap(Utterance.init)
            items = append ? items + page.filter { new in !items.contains { $0.id == new.id } } : page
            total = data["total"].int ?? 0
            labeled = data["labeled"].int ?? 0
            matching = data["matching"].int ?? 0
            offset = from + page.count
            notice = data["enabled"].bool == false ? "The speech archive is not configured: set picrawler_speech_record: true in Ansible and deploy."
                : data["sensor"].string != "online" ? "The speech sensor is offline, nothing is being recorded right now."
                : data["recording"].bool == false ? "The speech sensor runs without record_dir: new utterances are not archived." : ""
            loaded = true
        }
    }

    private func play(_ item: Utterance, mic: String? = nil) async {
        let key = item.id + (mic.map { "?\($0)" } ?? "")
        if clip.playing == key { clip.stop(); return }
        await model.run("Playback") { client in
            let data = try await client.data("utterances/\(item.id).wav", mic.map { ["mic": $0] } ?? [:])
            try clip.play(data, key: key)
        }
    }

    /// verdict "save" = the transcript as typed; nil removes the label.
    private func save(_ item: Utterance, _ verdict: String?, _ proxy: ScrollViewProxy) async {
        let text = (drafts[item.id] ?? Self.known(item)).trimmingCharacters(in: .whitespacesAndNewlines)
        var body: [String: Any] = ["verdict": verdict ?? NSNull(), "text": ""]
        if verdict == "save" {
            guard !text.isEmpty else { model.message = "Empty transcript: mark it as noise or unclear instead."; return }
            body = ["verdict": Utterance.norm(text) == Utterance.norm(item.text) ? "ok" : "fixed", "text": text]
        }
        await model.run("Label") { client in
            let label = try await client.post("api/utterances/\(item.id)/label", body)["label"]
            guard let index = items.firstIndex(where: { $0.id == item.id }) else { return }
            labeled += (label.exists ? 1 : 0) - (items[index].verdict == nil ? 0 : 1)
            items[index].set(label: label)
            drafts[item.id] = nil
            guard verdict != nil, let next = items[(index + 1)...].first(where: { $0.verdict == nil }) else { return }
            withAnimation { proxy.scrollTo(next.id, anchor: .center) }
            await play(next)
        }
    }

    private func delete(_ item: Utterance) async {
        if await model.run("Delete failed", { try await $0.post("api/utterances/\(item.id)/delete") }) {
            clip.stop()
            items.removeAll { $0.id == item.id }
            total -= 1
            matching -= 1
            offset = max(0, offset - 1)
            if item.verdict != nil { labeled -= 1 }
        }
    }

    private func shareWAV(_ item: Utterance) async {
        let name = item.id.replacingOccurrences(of: "/", with: "-") + ".wav"
        await model.run("WAV") { share = ShareItem(url: try await $0.download("utterances/\(item.id).wav", as: name)) }
    }

    private func exportAll() async {
        await model.run("Export") { share = ShareItem(url: try await $0.download("api/utterances/export.zip", as: "picrawler-speech.zip")) }
    }
}

private struct UtteranceCard: View {
    let item: Utterance
    @Binding var draft: String
    let clip: ClipPlayer
    let play: (String?) -> Void
    let save: (String?) -> Void
    let share: () -> Void
    let delete: () -> Void

    private static let verdicts = ["ok": "correct", "fixed": "corrected", "noise": "noise", "unclear": "unclear"]

    var body: some View {
        Panel {
            HStack(alignment: .top, spacing: 12) {
                Button { play(nil) } label: {
                    Image(systemName: clip.playing == item.id ? "pause.circle.fill" : "play.circle.fill").font(.system(size: 34)).foregroundStyle(Theme.accent)
                }
                .accessibilityLabel(clip.playing == item.id ? "Pause" : "Play")
                VStack(alignment: .leading, spacing: 4) {
                    Text(item.meta).font(.system(size: 11, design: .monospaced)).foregroundStyle(Theme.muted)
                    Text(item.text.isEmpty ? "recognized nothing" : "recognized: “\(item.text)”").font(.system(size: 13)).foregroundStyle(Theme.muted)
                    if let verdict = item.verdict {
                        Tag("\(Self.verdicts[verdict] ?? verdict) · \(item.labelBy)", color: ["ok", "fixed"].contains(verdict) ? Theme.ok : Theme.muted)
                    }
                }
            }
            if item.mics.count > 1 { candidates }
            TextField("What was said", text: $draft).textFieldStyle(FieldStyle()).submitLabel(.done).onSubmit { save("save") }
            FlowLayout(spacing: 8) {
                Button("Save") { save("save") }.buttonStyle(SmallButtonStyle(kind: .primary))
                Button("Noise") { save("noise") }.buttonStyle(SmallButtonStyle())
                Button("Unclear") { save("unclear") }.buttonStyle(SmallButtonStyle())
                if item.verdict != nil { Button("Clear label") { save(nil) }.buttonStyle(SmallButtonStyle()) }
                Button("WAV", action: share).buttonStyle(SmallButtonStyle())
                Button("Delete", action: delete).buttonStyle(SmallButtonStyle(kind: .danger))
            }
        }
    }

    /// What every microphone heard; ★ marks the one the sensor kept.
    private var candidates: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(item.choice).font(.system(size: 11, design: .monospaced)).foregroundStyle(Theme.muted)
            ForEach(item.mics) { mic in
                HStack(spacing: 8) {
                    Button { play(mic.id) } label: {
                        Label(mic.id, systemImage: clip.playing == "\(item.id)?\(mic.id)" ? "pause.fill" : "play.fill")
                    }
                    .buttonStyle(SmallButtonStyle()).disabled(!item.tracks.contains(mic.id))
                    VStack(alignment: .leading, spacing: 1) {
                        Text((mic.id == item.mic ? "★ " : "") + (mic.text.isEmpty ? "nothing" : "“\(mic.text)”")).font(.system(size: 13)).foregroundStyle(Theme.text)
                        Text(facts(mic)).font(.system(size: 11, design: .monospaced)).foregroundStyle(Theme.muted)
                    }
                    Spacer(minLength: 0)
                    Button("Use") { draft = mic.text }.buttonStyle(SmallButtonStyle())
                }
            }
        }
    }

    private func facts(_ mic: Utterance.Mic) -> String {
        let right = item.truth.map { Utterance.norm(mic.text) == $0 ? "✓" : "✗" }
        return [mic.conf.map { "conf \(Fmt.number($0, 2))" }, mic.snr.map { "SNR \(Fmt.number($0)) dB" }, right].compactMap { $0 }.joined(separator: " · ")
    }
}

/// Release the microphone, pick one, and how well each hears.
struct MicrophonePanel: View {
    @EnvironmentObject var model: AppModel
    @State private var data = JSON(nil)
    @State private var volume = 100.0
    @State private var volumeHeld = false      // being dragged: the polling must not move it

    var body: some View {
        let online = data["sensor"].string == "online", mode = data["mode"].string ?? "auto", off = mode == "off"
        let names = data["microphones"].keys
        let all = names + data["stats"]["mics"].keys.filter { !names.contains($0) }
        Panel {
            PanelHeader("Microphone") {
                Text(!online ? "speech sensor offline" : !off ? "listening" : data["listening"].bool == false ? "off: the robot is not listening" : "switching off…")
                    .font(.system(size: 11, design: .monospaced)).foregroundStyle(Theme.muted)
            }
            Toggle("Microphone on", isOn: Binding(get: { !off }, set: { on in Task { await set(on ? "auto" : "off") } }))
                .tint(Theme.accent).disabled(!online)
            HStack {
                Text("Volume").foregroundStyle(Theme.muted)
                Slider(value: $volume, in: 5...100, step: 5) { held in
                    volumeHeld = held
                    if !held { Task { await send(["volume": Int(volume)]) } }
                }.tint(Theme.accent)
                Text(data["volume"].exists ? "\(Int(volume)) %" : "–").monospacedDigit().foregroundStyle(Theme.muted)
            }.disabled(!online || !data["volume"].exists)
            Note("Switch the microphone off for recordings with other tools. Meanwhile the robot hears no voice commands; it stays off across restarts until you switch it on again.")
            if all.count > 1 {
                FlowLayout(spacing: 8) {
                    ForEach(["auto"] + names, id: \.self) { name in
                        Button(name) { Task { await set(name) } }.buttonStyle(SmallButtonStyle(selected: name == mode)).disabled(!online)
                    }
                }
                TileGrid(tiles: all.map(tile))
                Note(summary)
            }
        }
        .task {
            while !Task.isCancelled {
                await load()
                try? await Task.sleep(for: .seconds(3))
            }
        }
    }

    private func load() async {
        guard let new = try? await model.client?.get("api/speech/mics") else { return }
        data = new
        if !volumeHeld, let percent = new["volume"].double { volume = percent }
    }

    private func set(_ mode: String) async { await send(["mode": mode]) }

    private func send(_ change: [String: Any]) async {
        if await model.run("Microphone", { try await $0.post("api/speech/microphone", change) }) {
            try? await Task.sleep(for: .milliseconds(500))
            await load()
        }
    }

    private func tile(_ name: String) -> Tile {
        let mic = data["microphones"][name], level = data["levels"][name], s = data["stats"]["mics"][name]
        let margin = level["rms_db"].double.flatMap { rms in level["noise_db"].double.map { rms - $0 } }
        var detail = ["level \(Fmt.number(level["rms_db"].double)) dB, noise \(Fmt.number(level["noise_db"].double)) dB, margin \(Fmt.number(margin)) dB",
                      "right on labels: \(Self.share(s["right"].int, s["n"].int))"]
        if let chosen = s["chosen"].int, chosen > 0 { detail.append("chosen \(chosen), right \(s["chosen_right"].int ?? 0)") }
        if s["mean_snr"].exists { detail.append("mean SNR \(Fmt.number(s["mean_snr"].double)) dB, confidence \(Fmt.number(s["mean_conf"].double, 2))") }
        if let error = mic["error"].string { detail.append(error) }
        let broken = mic["ok"].bool == false
        return Tile(label: name, value: broken ? (mic["error"].exists ? "missing" : "stalled") : mic["device"].string ?? "–",
                    level: broken ? .bad : mic.exists ? .ok : .neutral, detail: detail.joined(separator: "\n"))
    }

    private var summary: String {
        let c = data["stats"]["choice"]
        guard let n = c["n"].int, n > 0 else { return "No labeled recordings from several microphones yet. Margin = level minus noise floor; speech needs about 10 dB." }
        return "On \(n) labeled recordings: auto kept the right text \(Self.share(c["right"].int, n)); the best microphone each time would have \(Self.share(c["oracle"].int, n)). All microphones agreed \(c["agree"].int ?? 0) times, \(c["agree_right"].int ?? 0) of them right."
    }

    private static func share(_ a: Int?, _ b: Int?) -> String {
        guard let b, b > 0 else { return "–" }
        return "\(a ?? 0)/\(b) (\(Fmt.number(100 * Double(a ?? 0) / Double(b))) %)"
    }
}
