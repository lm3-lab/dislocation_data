import csv
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import h5py

from ddd_h5 import Run

TOOLS = Path(__file__).resolve().parents[1]
SCRIPT = TOOLS / "inspect_h5.py"
EXAMPLE = TOOLS.parent / "examples/sparse_uniaxial.h5"


def inspect(*args, cwd=None):
    """Run inspect_h5.py on the example; returns the CompletedProcess."""
    return subprocess.run([sys.executable, str(SCRIPT), str(EXAMPLE), *args],
                          capture_output=True, text=True, cwd=cwd)


class ReportTests(unittest.TestCase):
    def test_short_summary(self):
        res = inspect("-s")
        self.assertEqual(res.returncode, 0, res.stderr)
        lines = res.stdout.splitlines()
        self.assertTrue(lines[0].startswith("sparse_uniaxial.h5: "))
        self.assertIn("(format 0.2.0)", lines[0])
        self.assertIn("parent sparse_relax", lines[1])
        self.assertIn("jobs: 1", res.stdout)
        self.assertIn("snapshots: 101, steps 0 – 1000", res.stdout)
        self.assertIn("last step 1009:", res.stdout)

    def test_long_summary(self):
        res = inspect("-S")
        self.assertEqual(res.returncode, 0, res.stderr)
        for section in ("SIM SUMMARY REPORT", "SIM INPUT PARAMETERS",
                        "DISLOCATION NETWORK SUMMARY", "GLOBAL OUTPUTS SUMMARY"):
            self.assertIn(section, res.stdout)
        self.assertIn("Number of snapshots: 101", res.stdout)
        self.assertIn("Number of steps with data: 1009", res.stdout)
        self.assertIn("method: from_paradis", res.stdout)

    def test_provenance(self):
        res = inspect("-p")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("PROVENANCE", res.stdout)
        self.assertIn("job_0: utc ", res.stdout)
        self.assertIn("OpenDiS: ", res.stdout)
        self.assertIn("core/exadis: ", res.stdout)
        self.assertIn("Packed with DislocationDynamicsJonBlack: ", res.stdout)

    def test_no_option_prints_help(self):
        res = inspect()
        self.assertEqual(res.returncode, 1)
        self.assertIn("usage:", res.stdout)

    def test_old_format_fails_with_hint(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        old = tmp / "old.h5"
        with h5py.File(old, "w") as f:
            f.create_group("inputs")
        res = subprocess.run([sys.executable, str(SCRIPT), str(old), "-s"],
                             capture_output=True, text=True)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("upgrade_h5.py", res.stderr)
        # Browsing still works on any HDF5 file
        res = subprocess.run([sys.executable, str(SCRIPT), str(old), "-t"],
                             capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("inputs/ (0 items)", res.stdout)


class ViewTests(unittest.TestCase):
    def test_dataset_data(self):
        res = inspect("glo/raw", "-d")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("Dataset /global_outputs/raw_table:", res.stdout)
        self.assertIn("Shape: (1009,)", res.stdout)

    def test_latest_attrs_and_list(self):
        res = inspect("snap/latest", "-al")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("Attributes of /snapshots/latest", res.stdout)
        self.assertIn("@snapshot_id: ", res.stdout)
        self.assertIn("nodes (153,) 3 fields", res.stdout)

    def test_tree_truncates(self):
        res = inspect("-t", "-m", "5")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertTrue(res.stdout.startswith("/ (4 items)"))
        self.assertIn("... (99 more items)", res.stdout)

    def test_hidden_attrs(self):
        res = inspect("jobs/job_0/inputs/prms", "-a")
        self.assertIn("_* attrs hidden", res.stdout)
        self.assertNotIn("@_source_path", res.stdout)
        res = inspect("jobs/job_0/inputs/prms", "-a", "--all")
        self.assertIn("@_source_path", res.stdout)

    def test_bad_prefix_fails(self):
        res = inspect("nope")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("has no child 'nope'", res.stderr)
        res = inspect("snap/step_1")  # step_10, step_100, ...
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("could be any of", res.stderr)
        res = inspect("jobs/job_0/inputs/st")  # one match: strainhard_py
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("/jobs/job_0/inputs/strainhard_py text", res.stdout)


class ExtractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_table_to_csv(self):
        res = inspect("glo/raw", "-e", "-o", "raw.csv", cwd=self.tmp)
        self.assertEqual(res.returncode, 0, res.stderr)
        with open(self.tmp / "raw.csv", newline="") as f:
            rows = list(csv.reader(f))
        with Run(EXAMPLE) as run:
            table = run.file["global_outputs/raw_table"]
            self.assertEqual(len(rows) - 1, len(table))
            self.assertEqual(rows[0], list(table.dtype.names))

    def test_prms_to_json(self):
        res = inspect("jobs/job_0/inputs/prms", "-e", cwd=self.tmp)
        self.assertEqual(res.returncode, 0, res.stderr)
        written = [p for p in self.tmp.iterdir() if p.suffix == ".json"]
        self.assertEqual(len(written), 1)
        with Run(EXAMPLE) as run:
            self.assertEqual(json.loads(written[0].read_text()), run.prms(0))

    def test_driver_to_text(self):
        res = inspect("jobs/job_0/inputs/strainhard_py", "-e", "-o", "drv.py",
                      cwd=self.tmp)
        self.assertEqual(res.returncode, 0, res.stderr)
        with Run(EXAMPLE) as run:
            self.assertEqual((self.tmp / "drv.py").read_text(),
                             run.input_text(0, "strainhard_py"))

    def test_refuses_to_overwrite(self):
        (self.tmp / "raw.csv").write_text("keep")
        res = inspect("glo/raw", "-e", "-o", "raw.csv", cwd=self.tmp)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("exists", res.stderr)
        self.assertEqual((self.tmp / "raw.csv").read_text(), "keep")

    def test_snapshot_not_supported(self):
        res = inspect("snap/latest", "-e", cwd=self.tmp)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("not supported", res.stderr)
        self.assertIn("h5_to_restart.py", res.stderr)
        self.assertEqual(list(self.tmp.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
