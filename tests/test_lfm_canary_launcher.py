from decimal import Decimal
import json
import sys
from types import SimpleNamespace

import pytest

from scripts import launch_lfm_canary as launcher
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
    assert config["results_volume_version"] == 2
    assert "src/mixed_domain_pruning/lfm_scoring.py" in config["source_files"]
    assert "scripts/lfm_bounded_canary.py" in config["source_files"]
    assert "scripts/launch_lfm_canary.py" in config["source_files"]
    assert configuration_hash(config) == configuration_hash(run_config())


@pytest.fixture
def fake_launch(monkeypatch):
    """Exercise dispatch wiring without importing or contacting real Modal."""
    calls = []

    class App:
        # The real App exposes app_id and deliberately has no object_id.
        app_id = "ap-test-public-id"

        def get_dashboard_url(self):
            return "https://modal.com/apps/test/ap-test-public-id"

    app = App()

    class Image:
        def add_local_file(self, *args, **kwargs):
            return self

    class Ledger:
        def __init__(self, path):
            pass

        def reserve(self, config, reservation, **kwargs):
            calls.append(("reserve", kwargs))
            return "a" * 64

        def record_launch(self, identity, **kwargs):
            calls.append(("record_launch", kwargs))

    class Volume:
        def hydrate(self):
            calls.append(("volume_hydrate", {}))

    def from_name(*args, **kwargs):
        assert kwargs["version"] == 2
        return Volume()

    def create(*args, **kwargs):
        calls.append(("sandbox_create", {**kwargs, "_entry": args[2]}))
        return SimpleNamespace(object_id="sb-test-existing")

    fake_modal = SimpleNamespace(
        App=SimpleNamespace(lookup=lambda *args, **kwargs: app),
        Image=SimpleNamespace(from_id=lambda *args: Image()),
        Volume=SimpleNamespace(from_name=from_name),
        Sandbox=SimpleNamespace(create=create),
    )
    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    monkeypatch.setattr(sys, "argv", ["launch_lfm_canary.py", "--launch"])
    monkeypatch.setattr(launcher, "run_config", lambda: {"stage": "test-only"})
    monkeypatch.setattr(launcher.subprocess, "check_output", lambda *args, **kwargs: "")
    monkeypatch.setattr(launcher.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(launcher, "command_json", lambda args: [] if "container" in args else VERIFIED_RATES)
    monkeypatch.setattr(launcher, "BudgetLedger", Ledger)
    return app, calls


def test_launch_records_public_app_id_without_object_id(fake_launch, capsys):
    app, calls = fake_launch
    assert not hasattr(app, "object_id")
    launcher.main()
    assert [name for name, _ in calls] == ["reserve", "volume_hydrate", "sandbox_create", "record_launch"]
    sandbox_args = calls[-2][1]
    assert "--volume-version 2" in sandbox_args["_entry"]
    assert calls[-1][1] == {"app_id": "ap-test-public-id", "call_id": "sb-test-existing"}
    output = json.loads(capsys.readouterr().out)
    assert output["app_id"] == "ap-test-public-id"
    assert output["sandbox_id"] == "sb-test-existing"


@pytest.mark.parametrize("app_id", [None, "", "   ", 123])
def test_missing_public_app_id_fails_before_paid_sandbox(fake_launch, app_id):
    app, calls = fake_launch
    app.app_id = app_id
    with pytest.raises(RuntimeError, match="no public app_id"):
        launcher.main()
    assert [name for name, _ in calls] == ["reserve"]
