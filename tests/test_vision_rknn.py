"""The Rockchip NPU detector and the duck's camera, without either."""
import json
import os
import pathlib
import socket
import struct
import tempfile
import threading
import time
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


class Net:
    input_shape, output_shape = (320, 320, 3), (5, 2100)

    def __init__(self, *boxes, unit=1.0):
        """boxes: (cx, cy, w, h, score) in pixels of the network's input."""
        self.raw = np.zeros(self.output_shape, np.float32)
        self.raw[0] = np.linspace(4, 316, 2100)          # anchors all over the input
        for i, box in enumerate(boxes):
            self.raw[:, i] = box
        self.raw[:4] *= unit

    def run(self, frame):
        self.frame = frame
        return self.raw


@unittest.skipIf(np is None, "numpy missing")
class RknnTest(unittest.TestCase):

    def detect(self, person, duck=None):
        from services.vision.rknn import RknnDetector
        nets = {"person_detect.rknn": person, "duck_detect.rknn": duck or Net()}
        detector = RknnDetector(list(nets), load=nets.get)
        return detector.detect(np.zeros((320, 180, 3), np.uint8))[0]

    def test_boxes_in_pixels_or_fractions_come_back_to_the_frame(self):
        # 180x320 upright: 70 px of grey on the left and right of the input
        for unit in (1.0, 1 / 320):
            objects = self.detect(Net((160, 160, 90, 160, 0.9), (162, 161, 90, 160, 0.8), unit=unit))
            self.assertEqual(objects, [{"label": "person", "score": 0.9, "box": [0.25, 0.25, 0.75, 0.75]}])

    def test_the_surer_network_wins_on_the_same_spot(self):
        person, duck = (160, 160, 90, 160), (161, 160, 90, 158)
        self.assertEqual([o["label"] for o in self.detect(Net((*person, 0.9)), Net((*duck, 0.5)))], ["person"])
        self.assertEqual([o["label"] for o in self.detect(Net((*person, 0.5)), Net((*duck, 0.9)))], ["duck"])
        self.assertEqual(len(self.detect(Net((*person, 0.9)), Net((90, 60, 20, 20, 0.5)))), 2)

    def test_without_the_runtime(self):
        from services.vision.inference import DetectorUnavailable, make_detector
        from services.vision.rknn import load_library
        with self.assertRaises(DetectorUnavailable):
            load_library("no-such-librknnrt.so")
        with self.assertRaises(DetectorUnavailable):         # no face network: the stream stays blank
            make_detector("face.rknn", None, faces=True)
        with self.assertRaises(DetectorUnavailable):
            make_detector(["a.tflite", "b.tflite"], None)


@unittest.skipIf(np is None, "numpy missing")
class MediadTest(unittest.TestCase):

    def serve(self, header, data):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = os.path.join(folder.name, "media.sock")
        server = socket.socket(socket.AF_UNIX)
        self.addCleanup(server.close)
        server.bind(path)
        server.listen()

        def answer():
            connection, _ = server.accept()
            with connection:
                connection.recv(1000)
                connection.sendall(json.dumps(header).encode() + b"\n" + data)

        threading.Thread(target=answer, daemon=True).start()
        return path

    def test_an_upright_rgb_picture(self):
        from services.vision.camera import FrameBuffer
        from services.vision.mediad import MediadCamera
        # lying on its side: the left half red, so upright (turned clockwise) the upper half is
        red, grey = bytes((90, 81, 240, 81)), bytes((128, 126, 128, 126))
        path = self.serve({"result": {"width": 8, "height": 4, "bytes": 64, "format": "UYVY", "rotate": 90}},
                          (red * 2 + grey * 2) * 4)
        rgb = MediadCamera(FrameBuffer(), path).capture_lores()
        self.assertEqual(rgb.shape, (8, 4, 3))
        self.assertTrue((rgb[:4, :, 0] > 240).all() and (rgb[:4, :, 1] < 10).all())
        self.assertTrue((abs(rgb[4:].astype(int) - 128) < 3).all())

    def camera(self, read, **settings):
        try:
            import PIL  # noqa: F401
        except ImportError:
            self.skipTest("Pillow missing")
        from services.vision.camera import FrameBuffer
        from services.vision.mediad import MediadCamera
        buffer = FrameBuffer()
        camera = MediadCamera(buffer, "", read=read, **settings)
        self.addCleanup(camera.stop)
        return camera, buffer

    @staticmethod
    def picture(path=None):
        return {"rotate": 0}, np.full((4, 4, 4), 128, np.uint8)

    def test_the_stream_does_not_wait_for_the_networks(self):
        camera, buffer = self.camera(self.picture, stream_fps=100)
        filtered = []
        camera.set_filter(lambda image: filtered.append(image.shape))
        camera.viewers = lambda: 1
        camera.start()
        seq = 0
        for _ in range(5):                      # nobody calls capture_lores()
            seq, jpeg = buffer.wait(seq)
            self.assertTrue(jpeg.startswith(b"\xff\xd8"))
        self.assertGreaterEqual(len(filtered), 5)      # every picture passes the face blurring
        self.assertEqual(camera.capture_lores().shape, (4, 8, 3))
        camera.viewers = lambda: 0
        deadline = time.monotonic() + 3
        while buffer.latest() is not None and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertIsNone(buffer.latest())

    def test_without_viewers_only_the_networks_ask(self):
        asked = []

        def read(path):
            asked.append(threading.current_thread())
            return self.picture()

        camera, buffer = self.camera(read, fps=100)
        camera.start()
        time.sleep(0.3)
        self.assertEqual(asked, [])
        camera.capture_lores()
        self.assertEqual(asked, [threading.current_thread()])
        self.assertIsNone(buffer.latest())

    def test_a_lost_camera_reaches_the_networks_and_comes_back(self):
        lost = threading.Event()

        def read(path):
            if lost.is_set():
                raise OSError("mediad: no answer")
            return self.picture()

        camera, buffer = self.camera(read, fps=100, stream_fps=100)
        camera.viewers = lambda: 1
        camera.start()
        self.assertIsNotNone(buffer.wait(0)[1])
        lost.set()
        with self.assertRaises(OSError):
            for _ in range(5):                  # one picture may still be waiting
                camera.capture_lores()
        lost.clear()
        self.assertEqual(camera.capture_lores().shape, (4, 8, 3))

    def test_no_picture_is_an_os_error(self):
        from services.vision.mediad import read_frame
        header = {"width": 8, "height": 4, "bytes": 64, "format": "UYVY"}
        for answer, data in (({"error": {"message": "no camera"}}, b""), ({"result": header}, b"short"),
                             ({"result": dict(header, format="NV12")}, b""), ({"result": dict(header, bytes=9)}, b"")):
            with self.assertRaises(OSError):
                read_frame(self.serve(answer, data))


@unittest.skipIf(np is None, "numpy missing")
class WebcamTest(unittest.TestCase):

    def test_depth_grid(self):
        from spikes.microduck.vm import webcam
        depth = np.full((518, 518), 6.0)
        depth[:260, :260] = 1.0                      # something near, up and to the left
        distances, status = webcam.grid(depth)
        self.assertEqual((status[0], status[7], status[63]), (webcam.MEASURED, webcam.NOTHING, webcam.NOTHING))
        self.assertTrue(1000 <= distances[27] < distances[0] < 1200)       # the beam in the corner is longer
        self.assertEqual(struct.calcsize("<I") + webcam.BYTES, 460804)

    def test_depth_from_another_computer(self):
        from spikes.microduck.vm import webcam

        class Network:
            def look(self, data):
                return [data[0]] * 64, [webcam.MEASURED] * 64

        server = webcam.Server(("127.0.0.1", 0), webcam.DepthServer)
        server.network = Network()
        self.addCleanup(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        remote = webcam.RemoteNetwork("127.0.0.1:%d" % server.server_address[1])
        for value in (7, 9):
            distances, status = remote.look(bytes([value]) * (webcam.SIDE ** 2 * 3))
            self.assertEqual((distances, status), ([value] * 64, [webcam.MEASURED] * 64))
        remote.connection[0].close()
        with self.assertRaises(OSError):
            webcam.RemoteNetwork("127.0.0.1:1", timeout=0.5).look(b"")

    def test_the_vm_script_knows_the_same_ports(self):
        text = (pathlib.Path(__file__).parent.parent / "spikes/microduck/vm/vm.sh").read_text()
        for name in ("CAMERA_PORT=7911", "DEPTH_PORT=7912", "NPU_PORT=7950", "VIDEO_PORT=8089"):
            self.assertIn(name, text)


if __name__ == "__main__":
    unittest.main()
