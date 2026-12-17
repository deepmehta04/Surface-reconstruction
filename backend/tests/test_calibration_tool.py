import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("convert_calibration", ROOT / "tools" / "convert_calibration.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)

from app.pipeline.calibration_parser import parse_calibration

KITTI = """calib_time: 09-Jan-2012 13:57:47
S_rect_02: 1.242000e+03 3.750000e+02
P_rect_02: 7.215377e+02 0.000000e+00 6.095593e+02 4.485728e+01 0.000000e+00 7.215377e+02 1.728540e+02 2.163791e-01 0.000000e+00 0.000000e+00 1.000000e+00 2.745884e-03
S_rect_03: 1.242000e+03 3.750000e+02
P_rect_03: 7.215377e+02 0.000000e+00 6.095593e+02 -3.395242e+02 0.000000e+00 7.215377e+02 1.728540e+02 2.199936e-03 0.000000e+00 0.000000e+00 1.000000e+00 2.729905e-03
"""


def test_kitti_baseline_is_about_54cm():
    d = tool.kitti(KITTI)
    assert d["units"] == "meters" and d["baseline"] == pytest.approx(0.5327, abs=1e-3)
    _, s = parse_calibration(json.dumps(d))
    assert s.baseline_distance_mm == pytest.approx(532.7, abs=1.0)


def test_kitti_wrong_order_rejected():
    with pytest.raises(ValueError):
        tool.kitti(KITTI, left="03", right="02")


def test_manual_focal_px():
    d = tool.manual(120, 4.0, 6.17, 1920, 1080)
    assert d["focal_length_px"] == pytest.approx(1244.74, abs=0.05)
    _, s = parse_calibration(json.dumps(d))
    assert s.baseline_distance_mm == 120


def test_cli_roundtrip_middlebury(tmp_path):
    src = tmp_path / "calib.txt"
    src.write_text("cam0=[3997.684 0 1176.728; 0 3997.684 1011.728; 0 0 1]\ncam1=[3997.684 0 1307.839; 0 3997.684 1011.728; 0 0 1]\n"
                   "doffs=131.111\nbaseline=193.001\nwidth=2964\nheight=1988\nndisp=280\n")
    out = tmp_path / "c.json"
    assert tool.main(["middlebury", str(src), "-o", str(out)]) == 0
    _, s = parse_calibration(out.read_text())
    assert s.baseline_distance_mm == pytest.approx(193.001) and s.doffs_px == pytest.approx(131.111)
