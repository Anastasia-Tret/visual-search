import numpy as np
from src.ood_calibrate import ece


def test_ece_calibrated():
    # conf = 0.5, accuracy = 0.5 в том же бине -> ECE = 0
    assert ece(np.array([0.5, 0.5]), np.array([1, 0])) < 1e-9


def test_ece_miscalibrated():
    # conf = 0.9, accuracy = 0 -> ECE = 0.9
    assert abs(ece(np.array([0.9, 0.9]), np.array([0, 0])) - 0.9) < 1e-9




