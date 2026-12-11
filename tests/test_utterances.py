import json
import os
import shutil
import tempfile
import unittest

from services.web.utterances import UtteranceError, UtteranceStore, make_demo


class UtteranceStoreTest(unittest.TestCase):

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        make_demo(self.root, wall=lambda: 1796754817.0)
        self.store = UtteranceStore(self.root, wall=lambda: 1796760000.0)

    def test_newest_first_with_filters_and_paging(self):
        page = self.store.list("all", limit=4)
        self.assertEqual((page["total"], page["labeled"], len(page["items"])), (6, 2, 4))
        ts = [i["ts"] for i in page["items"]]
        self.assertEqual(ts, sorted(ts, reverse=True))
        self.assertEqual(len(self.store.list("all", offset=4)["items"]), 2)
        self.assertTrue(all(i["label"] is None for i in self.store.list("unlabeled")["items"]))
        self.assertEqual({i["label"]["verdict"] for i in self.store.list("labeled")["items"]}, {"ok", "fixed"})
        with self.assertRaises(UtteranceError):
            self.store.list("mine")

    def test_cut_off_recordings_are_left_out(self):
        newest = self.store.list("all")["items"][0]["id"]
        day = newest.split("/")[0]
        open(os.path.join(self.root, day, "235959-999.wav"), "wb").close()            # power lost mid-write
        with open(os.path.join(self.root, day, "235959-998.wav.part"), "wb") as fh:
            fh.write(b"RIFF" + b"\0" * 100)
        page = self.store.list("all")
        self.assertEqual(page["total"], 6)
        self.assertEqual(page["items"][0]["id"], newest)

    @unittest.skipIf(hasattr(os, "geteuid") and os.geteuid() == 0, "root reads everything")
    def test_unreadable_archive_says_why(self):
        os.chmod(self.root, 0o000)
        self.addCleanup(os.chmod, self.root, 0o755)
        with self.assertRaises(UtteranceError) as e:
            self.store.list("all")
        self.assertEqual(e.exception.status, 503)
        self.assertIn("group", str(e.exception))

    def test_label_rules(self):
        utt = self.store.list("unlabeled")["items"][0]["id"]
        with self.assertRaises(UtteranceError):
            self.store.set_label(utt, "fixed", "   ", "anna")       # a transcript is needed
        self.assertEqual(self.store.set_label(utt, "noise", "ignored", "anna")["text"], "")
        label = self.store.set_label(utt, "ok", "Krabbler  steh auf", "anna")
        self.assertEqual((label["text"], label["user"], label["ts"]), ("Krabbler steh auf", "anna", 1796760000.0))
        path = os.path.join(self.root, utt + ".label.json")
        with open(path, encoding="utf-8") as fh:
            self.assertEqual(json.load(fh)["verdict"], "ok")
        self.assertEqual(os.stat(path).st_mode & 0o777, 0o660)
        self.assertFalse(os.path.exists(path + ".tmp"))
        self.assertIsNone(self.store.set_label(utt, None, "", "anna"))
        self.assertFalse(os.path.exists(path))

    def test_ids_cannot_leave_the_archive(self):
        for bad in ("../etc/passwd", "2026-12-08/../../x", "2026-12-08/193000-250.wav", "", None):
            with self.assertRaises(UtteranceError):
                self.store.wav_path(bad)
        with self.assertRaises(UtteranceError):
            self.store.get("2020-01-01/000000-000")             # well formed, but missing

    def test_delete_removes_all_files_and_empty_day(self):
        items = self.store.list("all")["items"]
        labeled = next(i for i in items if i["label"])
        self.store.delete(labeled["id"])
        base = os.path.join(self.root, labeled["id"])
        self.assertFalse(any(os.path.exists(base + ext) for ext in (".wav", ".json", ".label.json")))
        self.assertEqual(self.store.list("all")["total"], 5)
        for item in self.store.list("all")["items"]:
            self.store.delete(item["id"])
        self.assertEqual(os.listdir(self.root), [])

    def test_disabled_store(self):
        store = UtteranceStore("")
        self.assertFalse(store.enabled)
        self.assertEqual(store.list()["total"], 0)


if __name__ == "__main__":
    unittest.main()
