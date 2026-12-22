"""默沙东知识库恢复计划的确定性测试，不访问网络或真实知识库。"""

import importlib.util
import tempfile
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "kb_build" / "fetch_msd.py"
SPEC = importlib.util.spec_from_file_location("kb_fetch_msd", MODULE_PATH)
fetch_msd = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fetch_msd)


class TestRestorationPlan(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.tempdir.name)
        self.manifest = {
            "missing-a": {"status": "ok", "url": "https://example.com/a", "file": "a.pdf"},
            "existing-b": {"status": "ok", "url": "https://example.com/b", "file": "b.pdf"},
            "missing-c": {"status": "ok", "url": "https://example.com/c", "file": "c.pdf"},
            "skipped": {"status": "skipped", "url": "https://example.com/s"},
            "duplicate": {"status": "duplicate_name", "url": "https://example.com/d", "file": "d.pdf"},
            "incomplete": {"status": "ok", "url": "https://example.com/x"},
        }
        (self.data_dir / "b.pdf").write_bytes(b"%PDF-existing")

    def tearDown(self):
        self.tempdir.cleanup()

    def test_only_successful_records_with_missing_files_are_restored(self):
        self.assertEqual(
            fetch_msd.restoration_plan(self.manifest, self.data_dir),
            [("missing-a", "https://example.com/a"), ("missing-c", "https://example.com/c")],
        )

    def test_target_limits_without_reordering(self):
        self.assertEqual(
            fetch_msd.restoration_plan(self.manifest, self.data_dir, target=1),
            [("missing-a", "https://example.com/a")],
        )

    def test_all_existing_files_produce_empty_plan(self):
        (self.data_dir / "a.pdf").write_bytes(b"%PDF-a")
        (self.data_dir / "c.pdf").write_bytes(b"%PDF-c")
        self.assertEqual(fetch_msd.restoration_plan(self.manifest, self.data_dir), [])


class TestSourceUrlExtraction(unittest.TestCase):
    def test_wrapped_long_url_is_restored_without_spaces(self):
        text = (
            "来源 URL：https://www.msdmanuals.cn/home/cancer/tumors-of-\n"
            "the-digestive-system/pancreatic-cancer\n获取日期：2026-12-23\n正文"
        )
        self.assertEqual(
            fetch_msd.extract_source_url(text),
            "https://www.msdmanuals.cn/home/cancer/tumors-of-the-digestive-system/pancreatic-cancer",
        )

    def test_missing_source_url_returns_none(self):
        self.assertIsNone(fetch_msd.extract_source_url("普通药品说明书\n第 1 页"))


if __name__ == "__main__":
    unittest.main()
