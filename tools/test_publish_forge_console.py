import unittest
import publish_forge_console as p


class TestForgePublisher(unittest.TestCase):
    def setUp(self):
        self.sdk = "docker"
        self.files = {name: (oid, None) for name, oid in p.WRAPPERS.items()}
        self.files[p.ARCHIVE] = ("archive-pointer", p.ARCHIVE_SHA)
        self.assets = {name: name.encode() for name in p.PATHS}
        self.files.update({name: (p.blob(data), None) for name, data in self.assets.items()})
        self.files["preserved.txt"] = ("blob-preserved", None)
        self.before = dict(self.files)

    def test_noop_and_exact_single_change(self):
        self.assertEqual({}, p.change_plan(self.sdk, self.files, self.assets))
        self.assets["index.html"] = b"changed"
        changes = p.change_plan(self.sdk, self.files, self.assets)
        self.assertEqual({"index.html": b"changed"}, changes)
        after = {**self.before, "index.html": (p.blob(b"changed"), None)}
        p.verify_tree(self.before, after, changes)

    def test_change_plan_rejects_wrong_sdk(self):
        with self.assertRaises(ValueError):
            p.change_plan("other-sdk", self.files, self.assets)

    def test_change_plan_rejects_wrapper_mismatch(self):
        name = next(iter(p.WRAPPERS))
        self.files[name] = ("wrong-blob", None)
        with self.assertRaises(ValueError):
            p.change_plan(self.sdk, self.files, self.assets)

    def test_change_plan_rejects_archive_mismatch(self):
        self.files[p.ARCHIVE] = ("archive-pointer", "wrong-sha256")
        with self.assertRaises(ValueError):
            p.change_plan(self.sdk, self.files, self.assets)

    def test_change_plan_rejects_unexpected_source_asset(self):
        self.assets["unexpected.zip"] = b"unexpected"
        with self.assertRaises(ValueError):
            p.change_plan(self.sdk, self.files, self.assets)

    def test_verify_tree_rejects_missing_preserved_file(self):
        after = dict(self.before)
        del after["preserved.txt"]
        with self.assertRaises(ValueError):
            p.verify_tree(self.before, after, {})