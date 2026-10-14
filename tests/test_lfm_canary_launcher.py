from decimal import Decimal

from scripts.launch_lfm_canary import VERIFIED_RATES, quote, run_config
from src.mixed_domain_pruning.budget import configuration_hash


def test_quote_includes_sandbox_rates_and_full_lifetime():
    bounded = quote(VERIFIED_RATES)
    assert bounded.max_runtime_seconds == 1800
    assert bounded.max_attempts == bounded.max_containers == bounded.gpu_count == 1
    assert bounded.cpu_cores == 4 and bounded.memory_gib == 96
    assert bounded.cpu_core_hour_usd == Decimal("0.141900")
    assert bounded.memory_gib_hour_usd == Decimal("0.024000")
    assert bounded.worst_case_usd() == Decimal("7.177937")
    assert bounded.worst_case_usd() < 200 - 20


def test_configuration_covers_sources_and_is_repeatable():
    config = run_config()
    assert config["stage"] == "lfm_engineering_canary_not_scientific_sweep"
    assert config["no_relaunch"] is True
    assert "src/mixed_domain_pruning/lfm_scoring.py" in config["source_files"]
    assert "scripts/lfm_bounded_canary.py" in config["source_files"]
    assert "scripts/launch_lfm_canary.py" in config["source_files"]
    assert configuration_hash(config) == configuration_hash(run_config())
