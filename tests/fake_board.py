"""In-memory stand-in for the servo board so the framework runs off-hardware.

install() makes picrawler.board.open_servos return a FakeServos: it records
every servo_move as (targets, speed) in .moves and never sleeps.
"""


class FakeServos:
    board = "fake"

    def __init__(self, count=12, init_angles=None, direction=None):
        self.pin_num = count
        self.offset = [0] * count
        self.direction = list(direction) if direction else [1] * count
        self.servo_positions = list(init_angles) if init_angles else [0] * count
        self.moves = []

    def servo_move(self, targets, speed=50, bpm=None):
        self.moves.append((list(targets), speed))
        self.servo_positions = list(targets)

    def set_offset(self, offset):
        self.offset = list(offset)


def install():
    from picrawler import board as boards

    def open_servos(channels, offsets_file, name="picrawler", init_angles=None, direction=None, **kwargs):
        return FakeServos(len(channels), init_angles, direction), boards.Detection("fake", "fake board")

    boards.open_servos = open_servos
