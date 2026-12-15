import unittest

from docs.prelabel_v9 import check_sources


class V9SourceTests(unittest.TestCase):
    def setUp(self):
        self.index = {
            sid: dict(source="simulation", label_source="simulation", review_status="pending",
                      simulation=dict(kind="plush"), parent_sample_id=None)
            for sid in "abc"
        }
        self.split = {"train": ["a"], "val": ["b"], "test": ["c"]}
        self.audit = {"frames": [dict(sample_id=sid, pose=i) for i, sid in enumerate(self.index)]}

    def test_distinct_poses_only(self):
        check_sources(self.index, self.split, self.audit)
        self.audit["frames"][2]["pose"] = 0
        with self.assertRaises(ValueError):
            check_sources(self.index, self.split, self.audit)

    def test_duplicate_audit_or_split(self):
        self.audit["frames"].append(self.audit["frames"][0])
        with self.assertRaises(ValueError):
            check_sources(self.index, self.split, self.audit)
        self.audit["frames"].pop()
        self.split["train"].append("c")
        with self.assertRaises(ValueError):
            check_sources(self.index, self.split, self.audit)

    def test_no_unrelated_or_rejected_samples(self):
        for key, value in [("source", "real"), ("label_source", "model_pseudo"),
                           ("review_status", "rejected"), ("parent_sample_id", "a"),
                           ("simulation", {"kind": "other"})]:
            sample = dict(self.index["b"], **{key: value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_sources(dict(self.index, b=sample), self.split, self.audit)
