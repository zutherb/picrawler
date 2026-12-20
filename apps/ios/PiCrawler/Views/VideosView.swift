import AVKit
import SwiftUI

/// A recording on the robot (services/web/recorder.py).
struct Recording: Identifiable, Equatable {
    let id: String
    let started: Date
    let duration: Double?
    let size: Double?
    let user: String?
    let poster, hasBoxes, hasPoses, hasMap, facesVisible: Bool
    let reason: String?

    init?(_ json: JSON) {
        guard let id = json["id"].string else { return nil }
        self.id = id
        started = json["started"].date ?? Date()
        duration = json["duration_s"].double
        size = json["size"].double
        user = json["user"].string
        poster = json["poster"].bool ?? false
        hasBoxes = json["has_boxes"].bool ?? false
        hasPoses = json["has_poses"].bool ?? false
        hasMap = json["has_map"].bool ?? false
        facesVisible = json["blur_faces"].bool == false
        reason = json["reason"].string.flatMap { $0.hasPrefix("stopped by") ? nil : $0 }
    }

    var meta: String { [Fmt.duration(duration), Fmt.size(size), user].compactMap { $0 }.joined(separator: " · ") }
}

/// Timed entries recorded next to a video, sorted by time.
struct Track<Value> {
    var entries: [(t: Double, value: Value)] = []

    /// The last entry at or before `t`, unless it is older than `ttl`.
    func at(_ t: Double, ttl: Double = .infinity) -> Value? {
        var low = 0, high = entries.count
        while low < high {
            let mid = (low + high) / 2
            if entries[mid].t <= t { low = mid + 1 } else { high = mid }
        }
        guard low > 0, t - entries[low - 1].t < ttl else { return nil }
        return entries[low - 1].value
    }
}

struct VideosView: View {
    @EnvironmentObject var model: AppModel
    @Environment(LiveData.self) private var live
    @State private var recordings: [Recording]?
    @State private var usage = ""
    @State private var playing: Recording?
    @State private var deleting: Recording?
    @State private var busy = false

    var body: some View {
        ScrollView {
            VStack(spacing: 14) {
                Panel {
                    PanelHeader("Videos") {
                        Spacer()
                        RecordButton(busy: $busy)
                    }
                    if live.recording.active {
                        Text("● REC \(Fmt.duration(live.recording.elapsed)) · \(Fmt.size(live.recording.size)) · by \(live.recording.user)")
                            .font(.system(size: 12, weight: .bold, design: .monospaced)).foregroundStyle(Theme.bad)
                    }
                    Note(usage)
                }
                if let playing { PlayerPanel(video: playing, close: { self.playing = nil }).id(playing.id) }
                if let recordings, recordings.isEmpty { Note("No videos yet. Start one with Record, here or on the Live page.") }
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 260), spacing: 14)], spacing: 14) {
                    ForEach(recordings ?? []) { video in
                        VideoCard(video: video, play: { playing = video }, delete: { deleting = video })
                    }
                }
            }
            .padding(14)
        }
        .refreshable { await load() }
        .task { await load() }
        .onChange(of: live.recording.active) { if !live.recording.active { Task { await load() } } }
        .confirmationDialog("Delete the video from \(deleting.map { Fmt.dateTime($0.started) } ?? "")?", isPresented: Binding(shows: $deleting),
                            titleVisibility: .visible, presenting: deleting) { video in
            Button("Delete", role: .destructive) { deleting = nil; Task { await delete(video) } }
            Button("Cancel", role: .cancel) { deleting = nil }
        }
    }

    private func load() async {
        await model.run("Videos") { client in
            let data = try await client.get("api/recordings")
            let list = data["recordings"].array.compactMap(Recording.init)
            recordings = list
            let u = data["usage"]
            usage = "\(list.count) \(list.count == 1 ? "video" : "videos") · \(Fmt.size(u["total"].double)) of \(Fmt.size(u["max_total"].double))"
                + (u["free"].double.map { " · \(Fmt.size($0)) free on disk" } ?? "")
        }
    }

    private func delete(_ video: Recording) async {
        if await model.run("Delete failed", { try await $0.post("api/recordings/\(video.id)/delete") }) {
            if playing == video { playing = nil }
            await load()
        }
    }
}

private struct VideoCard: View {
    @EnvironmentObject var model: AppModel
    let video: Recording
    let play: () -> Void
    let delete: () -> Void
    @State private var poster: UIImage?

    var body: some View {
        Panel {
            Button(action: play) {
                ZStack(alignment: .bottomTrailing) {
                    Theme.deep2
                    if let poster { Image(uiImage: poster).resizable().aspectRatio(contentMode: .fit) }
                    Image(systemName: "play.circle.fill").font(.system(size: 40)).foregroundStyle(.white.opacity(0.85))
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                    Text(Fmt.duration(video.duration)).font(.system(size: 12, design: .monospaced)).foregroundStyle(.white)
                        .padding(5).background(.black.opacity(0.6), in: RoundedRectangle(cornerRadius: 4)).padding(6)
                }
                .aspectRatio(16 / 9, contentMode: .fit)
                .clipShape(RoundedRectangle(cornerRadius: 10))
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Play the video from \(Fmt.dateTime(video.started))")
            VStack(alignment: .leading, spacing: 4) {
                Text(Fmt.dateTime(video.started)).font(.system(size: 14, weight: .semibold)).foregroundStyle(Theme.text)
                Text(video.meta).font(.system(size: 12)).foregroundStyle(Theme.muted)
            }
            FlowLayout(spacing: 8) {
                if video.facesVisible { Tag("faces visible", color: Theme.warn) }
                if let reason = video.reason { Tag(reason) }
                Button("Delete", action: delete).buttonStyle(SmallButtonStyle(kind: .danger))
            }
        }
        .task {
            if video.poster, let data = try? await model.client?.data("recordings/\(video.id).jpg") { poster = UIImage(data: data) }
        }
    }
}

/// Loads the video to the device first (the system player cannot use our session or a pinned
/// certificate), then plays it with the recorded boxes, pose and map.
private struct PlayerPanel: View {
    @EnvironmentObject var model: AppModel
    let video: Recording
    let close: () -> Void
    @State private var player: AVPlayer?
    @State private var file: URL?
    @State private var progress = 0.0
    @State private var failed = false
    @State private var aspect: CGFloat = 16 / 9
    @State private var boxes = Track<[Detection]>()
    @State private var poses = Track<Pose>()
    @State private var gestures = Track<String>()
    @State private var maps = Track<LocalMap?>()
    @AppStorage("showBoxes") private var showBoxes = true
    @AppStorage("showPose") private var showPoses = true
    @AppStorage("showVideoMap") private var showMap = true
    @State private var share: ShareItem?

    var body: some View {
        Panel {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text(Fmt.dateTime(video.started)).font(.system(size: 15, weight: .semibold)).foregroundStyle(Theme.text)
                    Text(video.meta).font(.system(size: 12)).foregroundStyle(Theme.muted)
                }
                Spacer()
                Button("Close", action: close).buttonStyle(SmallButtonStyle())
            }
            ZStack {
                Color.black
                if let player {
                    VideoPlayer(player: player) {
                        TimelineView(.periodic(from: .now, by: 0.1)) { _ in
                            let t = player.currentTime().seconds
                            SceneOverlay(objects: showBoxes ? boxes.at(t, ttl: 0.6) ?? [] : [],
                                         pose: showPoses ? poses.at(t, ttl: 0.6) : nil,
                                         gesture: showPoses ? gestures.at(t, ttl: 2) ?? "" : "")
                        }
                    }
                } else if failed {
                    Text("The video could not be loaded.").font(.system(size: 13)).foregroundStyle(Theme.muted)
                } else {
                    ProgressView(value: progress) { Text("Loading \(Fmt.size(video.size))").font(.system(size: 12)).foregroundStyle(Theme.muted) }
                        .padding(40)
                }
            }
            .aspectRatio(aspect, contentMode: .fit)
            .clipShape(RoundedRectangle(cornerRadius: 10))
            FlowLayout(spacing: 8) {
                if !boxes.entries.isEmpty { toggle("Boxes", $showBoxes) }
                if !poses.entries.isEmpty || !gestures.entries.isEmpty { toggle("Pose", $showPoses) }
                if !maps.entries.isEmpty { toggle("Map", $showMap) }
                Button("Save or share") { share = file.map(ShareItem.init) }.buttonStyle(SmallButtonStyle()).disabled(file == nil)
            }
            if showMap, !maps.entries.isEmpty, let player {
                TimelineView(.periodic(from: .now, by: 0.5)) { _ in
                    let map = maps.at(player.currentTime().seconds) ?? nil
                    VStack(alignment: .leading, spacing: 8) {
                        MapCanvas(map: map).frame(maxWidth: 360)
                        Note(Self.caption(map))
                    }
                }
            }
        }
        .task { await load() }
        .onDisappear {
            player?.pause()
            if let file { try? FileManager.default.removeItem(at: file.deletingLastPathComponent()) }
        }
        .sheet(item: $share) { ShareSheet(item: $0) }
    }

    private func toggle(_ title: String, _ value: Binding<Bool>) -> some View {
        Button(title) { value.wrappedValue.toggle() }.buttonStyle(SmallButtonStyle(selected: value.wrappedValue))
    }

    private static func caption(_ map: LocalMap?) -> String {
        guard let map else { return "No map yet at this point of the video." }
        if let message = map.message { return message }
        var parts = [map.status, Fmt.time(map.time)]
        if let n = map.nearest { parts.append("nearest \(Fmt.number(n.cm)) cm at \(Fmt.number(n.headingDeg))°") }
        return parts.joined(separator: " · ")
    }

    private func track(_ kind: String, _ client: RobotClient) async -> [(t: Double, json: JSON)] {
        let list = (try? await client.get("api/recordings/\(video.id)/\(kind)"))?["track"].array ?? []
        return list.compactMap { entry in entry["t"].double.map { ($0, entry) } }
    }

    private func load() async {
        guard let client = model.client else { return }
        if video.hasBoxes {
            boxes.entries = await track("boxes", client).map { ($0.t, $0.json["objects"].array.compactMap(Detection.init)) }
        }
        if video.hasPoses {
            let all = await track("poses", client)
            poses.entries = all.filter { $0.json["keypoints"].exists }.map { ($0.t, Pose($0.json["keypoints"])) }
            gestures.entries = all.filter { $0.json["gesture"].exists }.map { ($0.t, gestureText($0.json)) }
        }
        if video.hasMap { maps.entries = await track("map", client).map { ($0.t, LocalMap($0.json["map"])) } }
        let loaded = await model.run("Video") { client in
            let url = try await client.download("recordings/\(video.id).mp4", as: "picrawler-\(video.id).mp4") { done in
                Task { @MainActor in progress = done }
            }
            guard !Task.isCancelled else {                   // closed while loading
                try? FileManager.default.removeItem(at: url.deletingLastPathComponent())
                return
            }
            file = url
            let asset = AVURLAsset(url: url)
            if let size = try? await asset.loadTracks(withMediaType: .video).first?.load(.naturalSize), size.height > 0 {
                aspect = size.width / size.height
            }
            let player = AVPlayer(playerItem: AVPlayerItem(asset: asset))
            self.player = player
            player.play()
        }
        failed = !loaded
    }
}
