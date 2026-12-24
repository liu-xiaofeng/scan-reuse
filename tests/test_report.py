"""The report, the input table, the command line and the example of the README."""

import contextlib
import io
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

import scan_reuse as sr
from scan_reuse.cli import main
from scan_reuse.synthetic import cohort, event_probability

README = Path(__file__).parents[1] / "README.md"


def printed(function, *arguments):
    """What a function prints."""
    with contextlib.redirect_stdout(io.StringIO()) as output:
        function(*arguments)
    return output.getvalue()


class Report(unittest.TestCase):
    def setUp(self):
        data = cohort(50)
        self.v2 = sr.frame_groups(data.frames)
        self.data = dict(v1=data.v1, v2=self.v2, v3=data.v3, probability=event_probability(self.v2))
        self.options = dict(static=data.static, direction=np.where(np.arange(50) % 5, 1, -1))
        self.options |= dict(change=-self.v2, strata=np.array(["a", "b"])[np.arange(50) % 2])
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name) / "table.csv"

    def test_estimates(self):
        report = sr.evaluate(**self.data, draws=50)
        r = sr.exchange(**self.data)
        lines = {line.label.strip(): line for line in report.lines}
        loss = lines["Brier loss x 1,000, selected regions"]
        self.assertAlmostEqual(loss.values["shared"], 1000 * np.nanmean(r["loss_shared"]))
        self.assertAlmostEqual(loss.change[0], loss.values["shared"] - loss.values["disjoint"])
        parts = [line.change[0] for name, line in lines.items() if " term " in name]
        self.assertAlmostEqual(sum(parts), loss.change[0])

    def test_table(self):
        """A table gives the same report as the arrays."""
        sr.write_table(self.file, **self.data, **self.options)
        report = sr.evaluate(**self.data, **self.options, draws=50)
        self.assertEqual(str(report), str(sr.evaluate(**sr.read_table(self.file), draws=50)))

    def test_incomplete_table(self):
        sr.write_table(self.file, **self.data)
        lines = self.file.read_text().splitlines()
        cut = [line.rsplit(",", 3)[0] for line in lines]  # without v3 and the probabilities
        half = [line.rsplit(",", 1)[0] for line in lines]  # without p_v2b
        for wrong in (lines[:-1], [*lines, lines[-1]], cut, half, []):
            self.file.write_text("\n".join(wrong))
            with self.assertRaises(ValueError):
                sr.read_table(self.file)

    def test_undefined_scores(self):
        """No event has occurred, so the calibration intercept and the AUROC do not exist."""
        report = str(sr.evaluate(**self.data | dict(v3=self.v2.max(1) + 1), draws=50))
        self.assertRegex(report, r"AUROC, selected regions +n/a +n/a +n/a")

    def test_command_line(self):
        """score prints the report that demo has printed for the same participants."""
        demo = printed(main, ["demo", "--draws", "50", "--table", str(self.file)])
        report = self.file.with_name("report.csv")
        score = printed(main, ["score", str(self.file), "--draws", "50", "--csv", str(report)])
        self.assertTrue(demo.startswith(score.rstrip()))
        self.assertEqual(report.read_text().split(",")[0], "score")

    def test_readme(self):
        """The example of the README prints the output that the README shows."""
        blocks = re.search(r"```python\n(.*?)```.*?```text\n(.*?)```", README.read_text(), re.S)
        code, output = blocks.groups()
        self.assertEqual(printed(exec, code, {}), output)


if __name__ == "__main__":
    unittest.main()
