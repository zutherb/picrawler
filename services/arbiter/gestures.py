"""Gestures from body keypoints (sensor/vision/pose). Pure logic, no clock of its own.

right arm up   the person's own right wrist above the head, held still for HOLD_S
left arm up    the same with the left one; both at once mean nothing
wave           a raised hand (above its elbow) going sideways, back and forth

Lengths are measured in shoulder widths, so the distance to the camera
does not matter. After a gesture the hand has to come down first.
"""
import collections

RIGHT_UP, LEFT_UP, WAVE = "right arm up", "left arm up", "wave"
NOSE, EYES = 0, (1, 2)
SHOULDERS = (5, 6)
ARMS = ((5, 7, 9), (6, 8, 10))     # shoulder, elbow, wrist
ARM_UP = (LEFT_UP, RIGHT_UP)       # in the order of ARMS
MIN_SCORE = 0.3
MIN_FRAMES = 3
HOLD_S = 0.6             # arm up: this long above the head
WINDOW_S = 1.5           # wave: within this time ...
WAVE_TURNS = 2           # ... the hand changes direction this often ...
WAVE_WIDTH = 0.35        # ... with swings of at least this many shoulder widths
STILL_WIDTH = 0.3        # arm up: the hand moves less than this
GAP_S = 0.5              # no usable frame for this long: start over
MIN_SHOULDERS = 0.03     # seen from the side or far away: too small to measure


def valid(keypoints):
    return (isinstance(keypoints, list) and len(keypoints) == 17
            and all(isinstance(p, list) and len(p) == 3
                    and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in p) for p in keypoints))


def turns(values, least):
    """How often a track changes direction, counting only swings of at least `least`."""
    count, direction, extreme = 0, 0, values[0]
    for value in values[1:]:
        if direction == 0:
            if abs(value - extreme) >= least:
                direction, extreme = (1 if value > extreme else -1), value
        elif (value - extreme) * direction >= 0:
            extreme = value
        elif abs(value - extreme) >= least:
            count, direction, extreme = count + 1, -direction, value
    return count


class Gestures:

    def __init__(self):
        self.reset()

    def reset(self):
        self.tracks = [collections.deque(), collections.deque()]    # per arm: (time, wrist x, above the head)
        self.done = False         # a gesture was reported, the hand is still up
        self.seen_at = None

    def feed(self, keypoints, now):
        """One frame -> RIGHT_UP, LEFT_UP, WAVE or None."""
        if self.seen_at is not None and now - self.seen_at > GAP_S:
            self.reset()
        if not valid(keypoints):
            return None
        left, right = (keypoints[i] for i in SHOULDERS)
        width = abs(left[0] - right[0])
        if min(left[2], right[2]) < MIN_SCORE or width < MIN_SHOULDERS:
            return None
        self.seen_at = now
        head = [keypoints[i][1] for i in (NOSE,) + EYES if keypoints[i][2] >= MIN_SCORE]
        raised = False
        for track, (shoulder, elbow, wrist) in zip(self.tracks, ARMS):
            elbow, wrist = keypoints[elbow], keypoints[wrist]
            if min(elbow[2], wrist[2]) < MIN_SCORE:
                continue                                  # one blurred frame does not end a wave
            if wrist[1] >= elbow[1]:
                track.clear()
                continue
            raised = True
            track.append((now, wrist[0], bool(head) and wrist[1] < min(head)))
            while now - track[0][0] > WINDOW_S:
                track.popleft()
        if self.done:
            self.done = raised or any(self.tracks)
            return None
        if any(self._waves(track, width, now) for track in self.tracks):
            self.done = True
            return WAVE
        held = [self._held(track, width, now) for track in self.tracks]
        if not any(held):
            return None
        self.done = True                  # with both hands up too: one of them comes down first
        if any(self._above(track, now) for track, own in zip(self.tracks, held) if not own) or all(held):
            return None
        return ARM_UP[held.index(True)]

    @staticmethod
    def _waves(track, width, now):
        return (len(track) >= MIN_FRAMES and track[-1][0] == now
                and turns([x for _, x, _ in track], WAVE_WIDTH * width) >= WAVE_TURNS)

    @staticmethod
    def _above(track, now):
        """Was this hand above the head most of the last HOLD_S?"""
        recent = [above for at, _, above in track if now - at <= HOLD_S]
        return len(recent) >= MIN_FRAMES and sum(recent) * 2 > len(recent)

    @staticmethod
    def _held(track, width, now):
        if len(track) < MIN_FRAMES or track[-1][0] != now:
            return False
        held = []
        for at, x, above in reversed(track):
            if not above:
                break
            held.append((at, x))
        recent = [x for at, x in held if now - at <= HOLD_S]
        return bool(held and now - held[-1][0] >= HOLD_S and len(recent) >= MIN_FRAMES
                    and max(recent) - min(recent) < STILL_WIDTH * width)
