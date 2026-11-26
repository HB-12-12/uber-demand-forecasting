import pytest
from app import validate_inputs, classify_demand_and_surge, predict_horizon, ZONE_MAPPING

def test_ut01_valid_input():
    sample_zone = sorted(ZONE_MAPPING.keys())[0]
    d, h, hor = validate_inputs(sample_zone, "2014-04-22", 18, 2)
    assert h == 18
    assert hor == 2

def test_ut02_invalid_hour():
    sample_zone = sorted(ZONE_MAPPING.keys())[0]
    with pytest.raises(ValueError, match="Hour must be between 0 and 23"):
        validate_inputs(sample_zone, "2014-04-22", 25, 1)

def test_ut03_invalid_zone():
    with pytest.raises(ValueError, match="Invalid or missing zone"):
        validate_inputs("99.99_99.99", "2014-04-22", 12, 1)

def test_ut04_prediction_and_surge_rule():
    sample_zone = sorted(ZONE_MAPPING.keys())[0]
    results = predict_horizon(sample_zone, "2014-04-22", 18, 2)
    assert len(results) == 2
    assert results[0]["predicted_pickups"] >= 0
    level, rule, _ = classify_demand_and_surge(40)
    assert level == "HIGH"
    assert "Surge" in rule
