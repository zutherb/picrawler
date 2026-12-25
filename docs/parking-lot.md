# Parking lot

Ideas and open items that are known but not scheduled. Newest first;
move an item into a commit message (and out of here) when it is done.

## Agent

- **A memory of what the robot saw and did** (2026-12-25), after the gait and
  the IMU. Short notes with fixed fields (time, object, place, what is next to
  it; missions and how they ended), kept on the robot. Answers "where did you
  last see my bottle?", "what did you do today?", "have you been in the
  kitchen?", and lets `search_object` start where the thing was last seen.
  - First step: SQLite and an ordinary query as an agent tool, no embeddings;
    the reply from a table or one sentence by the Hailo's Qwen3 from the notes
    found, so that the small model has little to make up.
  - Similarity search (real RAG) only for free notes: "remember, the key is in
    the blue bowl", later "where is my key?".
  - Needs: rooms, so the map and the IMU (without them only "seen two hours
    ago"); the questions in the Vosk grammar; free notes need a recognizer
    without a grammar, and on our recordings none was good enough.
  - Not worth it: the manual or project docs, general knowledge.

## Speech

- **End the command soon after a wake word.** With a TV or stream
  running, voice activity detection hears speech all the time and closes
  an utterance only at its 10 s limit: "Roboter, komm her" was answered
  9 s after the wake (2026-12-14), and Vosk took 5 s for one 10 s
  utterance. After `sensor/speech/wake` a short command follows, so the
  speech sensor could close the utterance after a shorter pause or about
  4 s after the wake, whichever comes first.
- **Vosk confirmation while walking.** Under servo noise (5 dB) Vosk
  rejects real calls: the wake-word model alone found 37/50, with Vosk
  28/50. Maybe confirm only while standing, if the model alone does not
  wake falsely on servo noise; measure with real servo noise first.
- **Servo noise from the robot's own microphone.** Training and tests use
  the audio of a phone video. Record walking servos with the USB
  microphone (and the Fusion HAT+'s, once it is there), measure the real
  speech-to-noise ratio and retrain the wake word with it.

## Robot

- After an obstacle stop at an angle the ultrasonic reads too far (29 and
  36 cm at about 15 cm, 2026-12-24). The body now refuses forward until more
  than 60 cm are free or the robot turned or stepped back: covered by tests,
  not yet seen on the robot.
- The depth network squeezes distances (boxes at 150-190 cm come out at
  35-80 cm, 2026-12-25): the straight-line fit in `depth.py` cannot undo that.
  A power curve was better but still 50 % off. Until then the cliff stop is a
  guess and may miss a real edge.
- The camera's pitch changes with the stance (0 to 4 degrees up), one fixed
  `tilt_deg` is a compromise: take it from the IMU once it answers. The colour
  floor edge was switched off while the tilt was 9 degrees wrong: try it again.
- After a cliff stop the robot walks on after about 1 s while forward is still
  held (seen 2026-12-24), so it could creep over a real edge. Refuse forward
  while an edge is ahead, like the body does for obstacles; until then no
  tables and stairs.
- `explore.route` can say "arrived" on the wrong side of a wall: with the way
  blocked it accepts the nearest reachable cell within the room's radius.
- The mapper's free cells fade below the threshold after about 160 s without a
  new look (0.99 per second): check whether `go_to_room` loses its way on long walks.
- The IMU does not answer on I2C (2026-12-19, "no BNO08x on I2C").
- Run `sudo picrawler test servos` (wiring check after the board work).
- The second Pi 4 is also called `picrawler`: rename it; `picrawler.local`
  resolves to stale addresses (mDNS), use the IP until then.
- Remove the wake-word test environment `~/waketest` on the robot.
