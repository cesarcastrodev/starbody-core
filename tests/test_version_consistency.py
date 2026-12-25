"""Keep current-facing versions aligned while preserving historical study labels."""

from pathlib import Path
import unittest

try:
    import tomllib
except ImportError:
    import tomli as tomllib


ROOT = Path(__file__).resolve().parents[1]


class TestVersionConsistency(unittest.TestCase):
    def test_package_and_current_documentation(self):
        with (ROOT / "pyproject.toml").open("rb") as source:
            version = tomllib.load(source)["project"]["version"]
        expected = {
            "starbody/__init__.py": f'__version__ = "{version}"',
            "README.md": f"# starbody-core v{version}\n",
            "CITATION.cff": f'\nversion: "{version}"\n',
            "SECURITY.md": f"(`v{version}` / Cartridge",
            "docs/index.html": f'<span class="brand-tag">v{version}</span>',
            "docs/PITCH_ONE_PAGER.md": f"# Starbody Core (`v{version}`)",
        }
        for path, marker in expected.items():
            with self.subTest(path=path):
                self.assertIn(marker, (ROOT / path).read_text(encoding="utf-8"))
        self.assertIn("version = {" + version + "}", (ROOT / "README.md").read_text(encoding="utf-8"))
