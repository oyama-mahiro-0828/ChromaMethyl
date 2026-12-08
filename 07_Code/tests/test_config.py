from pathlib import Path
import yaml


def test_config_has_expected_shape():
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "model.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert cfg["window_bp"] == 10000
    assert cfg["channels"] == 160
    assert cfg["tracks"] == 39
    assert cfg["parameters"] == 1541399
