"""Issue 3 tests: digits/ bootstrap templates and 6 recorded read fixtures."""
from pathlib import Path
import cv2
import readverify

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures" / "reads"


def test_digits_templates_and_six_fixtures_replay():
    for d in range(10):
        assert (ROOT / "digits" / f"{d}.png").is_file()

    names = ["clean", "glow", "comma", "k_suffix", "two_digit", "blurred"]
    v = readverify.Verifier([0.10, 0.20, 0.50, 1.00], digits_dir=ROOT / "digits")
    results = {}
    for name in names:
        path = FIXTURES / f"{name}.png"
        assert path.is_file()
        img = cv2.imread(str(path))
        assert img is not None
        h, w = img.shape[:2]
        res = v.read(img, [4, 4, w - 8, h - 8], anchor=2050.0, last_accepted=None, last_stake=1.0)
        assert isinstance(res, readverify.Read)
        assert isinstance(res.reason, str) and res.reason
        results[name] = res

    assert results["clean"] == readverify.Read(True, 2050.0, "anchor")
    assert results["comma"].confirmed is False
    assert results["k_suffix"].confirmed is False
    assert results["two_digit"].confirmed is False
    assert results["blurred"].confirmed is False
