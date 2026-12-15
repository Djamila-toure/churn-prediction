import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data import generate  # noqa: E402


def test_generate_shape_and_target():
    df = generate(n=500, seed=1)
    assert df.shape == (500, 7)
    assert set(df["depart"].unique()) <= {0, 1}
