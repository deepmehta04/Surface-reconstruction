"""The 'stereo' calibration template (K_left, rotation_euler_degrees_xyz, T_left_to_right) must be accepted."""
import json
from pathlib import Path

import numpy as np
import pytest

from app.pipeline.calibration_parser import CalibrationValidationError, parse_calibration

ASSETS = Path(__file__).resolve().parent / "assets"


def _load(name):
    return json.loads((ASSETS / name).read_text())


def _parse(data, w=1920, h=1080):
    return parse_calibration(raw_content=json.dumps(data).encode(), file_name="t.json", image_width=w, image_height=h)


def test_user_template_is_accepted_and_matches_the_verified_calibration():
    calib, summary = _parse(_load("calibration_user_template.json"))
    ref, _ = _parse(_load("calibration_cal_crack.app.json"))
    assert summary.mode == "full_stereo_rig" and summary.status == "valid"
    assert np.allclose(calib.rotation_matrix, ref.rotation_matrix)
    assert np.allclose(calib.translation_vector, ref.translation_vector)
    assert np.allclose(calib.left_camera_matrix, ref.left_camera_matrix)
    assert abs(np.linalg.norm(calib.translation_vector) - 118.67) < 0.01


def test_intrinsic_convention_gives_a_different_rotation():
    data = _load("calibration_user_template.json")
    a, _ = _parse(data)
    data["rotation_convention"] = "intrinsic_xyz"
    b, _ = _parse(data)
    assert not np.allclose(a.rotation_matrix, b.rotation_matrix)


def test_translation_in_meters_is_converted_to_millimeters():
    data = _load("calibration_user_template.json")
    data["T_left_to_right"] = [x / 1000.0 for x in data["T_left_to_right"]]
    data["units"] = "meters"
    calib, _ = _parse(data)
    assert abs(np.linalg.norm(calib.translation_vector) - 118.67) < 0.01


@pytest.mark.parametrize("mutation,message", [
    (lambda d: d.pop("T_left_to_right"), "T_left_to_right"),
    (lambda d: d.update(rotation_convention="bogus"), "rotation_convention"),
    (lambda d: d.update(units="furlongs"), "units"),
    (lambda d: d.update(rotation_euler_degrees_xyz=[1, 2]), "three angles"),
])
def test_invalid_template_gives_a_clear_error(mutation, message):
    data = _load("calibration_user_template.json")
    mutation(data)
    with pytest.raises(CalibrationValidationError) as exc:
        _parse(data)
    assert message in str(exc.value)


def test_existing_formats_are_untouched():
    calib, summary = _parse(_load("calibration_cal_crack.app.json"))
    assert summary.mode == "full_stereo_rig"
