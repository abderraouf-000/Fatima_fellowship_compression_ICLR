"""CPU-only tests; all price numbers below are synthetic, not provider prices."""

from decimal import Decimal
import json
import multiprocessing
from pathlib import Path
import tempfile
import unittest

from src.mixed_domain_pruning.budget import BudgetError, BudgetLedger, ResourceQuote, configuration_hash


def quote(**changes):
    values = dict(
        gpu_count=1, cpu_cores="2", memory_gib="4", max_runtime_seconds=1800,
        max_idle_seconds=300, max_attempts=2, max_containers=1,
        gpu_hour_usd="2", cpu_core_hour_usd="0.1", memory_gib_hour_usd="0.01",
        storage_gib="10", storage_retention_seconds=3600,
        storage_gib_hour_usd="0.01", fixed_cost_usd="0.5", buffer_fraction="0.1",
        price_source="SYNTHETIC TEST PRICES", resource_bounds_reference="synthetic bounded deployment",
    )
    values.update(changes)
    return ResourceQuote(**values)


def competing_reservation(path, output):
    try:
        BudgetLedger(path).reserve({"same": "configuration"}, quote(), resource_bounds_confirmed=True)
        output.put("reserved")
    except BudgetError:
        output.put("rejected")


class ResourceQuoteTests(unittest.TestCase):
    def test_worst_case_includes_all_terms_and_rounds_up(self):
        # (2 + .2 + .04) * (1800 + 300)/3600 * 2 + .1 + .5, plus 10%.
        self.assertEqual(quote().worst_case_usd(), Decimal("3.534667"))
        self.assertEqual(quote(max_containers=2).worst_case_usd(), Decimal("6.409334"))
        self.assertEqual(ResourceQuote(**quote().to_dict()), quote())

    def test_invalid_numeric_inputs(self):
        for field in ("gpu_hour_usd", "cpu_cores", "memory_gib", "storage_gib", "fixed_cost_usd", "buffer_fraction"):
            for bad in ("NaN", float("inf"), "-1", True, None, "garbage"):
                with self.subTest(field=field, value=bad), self.assertRaises(BudgetError):
                    quote(**{field: bad})
        for field in ("max_runtime_seconds", "max_attempts", "max_containers"):
            for bad in (0, -1, 1.5, True, "2"):
                with self.subTest(field=field, value=bad), self.assertRaises(BudgetError):
                    quote(**{field: bad})

    def test_no_unbounded_or_unpriced_resources(self):
        for change in (
            {"gpu_hour_usd": 0}, {"cpu_core_hour_usd": 0}, {"memory_gib_hour_usd": 0},
            {"storage_gib_hour_usd": 0}, {"storage_retention_seconds": 0},
            {"buffer_fraction": 0}, {"price_source": " "}, {"resource_bounds_reference": ""},
        ):
            with self.subTest(change=change), self.assertRaises(BudgetError):
                quote(**change)
        self.assertGreater(quote(gpu_count=0, gpu_hour_usd=0, storage_gib=0, storage_retention_seconds=0, storage_gib_hour_usd=0).worst_case_usd(), 0)

    def test_configuration_identity_and_invalid_values(self):
        self.assertEqual(configuration_hash({"a": 1, "b": [2]}), configuration_hash({"b": [2], "a": 1}))
        self.assertNotEqual(configuration_hash({"revision": "a"}), configuration_hash({"revision": "b"}))
        for invalid in ({}, {1: "x"}, {"nested": {1: 2}}, {"bad": float("nan")}, {"bad": {1, 2}}, {"bad": (1, 2)}):
            with self.subTest(invalid=invalid), self.assertRaises(BudgetError):
                configuration_hash(invalid)


class BudgetLedgerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "budget.json"
        self.ledger = BudgetLedger(self.path)

    def reserve(self, config=None, resource_quote=None):
        return self.ledger.reserve(config or {"experiment": 1}, resource_quote or quote(), resource_bounds_confirmed=True)

    def finish(self, identity, billed="1"):
        self.ledger.complete(identity, resources_terminated=True, actual_billed_usd=billed, billing_reference="synthetic invoice")

    def test_requires_real_bound_attestation(self):
        for confirmation in (False, 1, "yes", None):
            with self.assertRaises(BudgetError):
                self.ledger.reserve({"run": 1}, quote(), resource_bounds_confirmed=confirmation)
        self.assertFalse(self.ledger.snapshot()["reservations"])

    def test_reservation_survives_crash_and_rejects_duplicate_or_different_stage(self):
        identity = self.reserve()
        reopened = BudgetLedger(self.path)
        self.assertEqual(reopened.snapshot()["reservations"][identity]["status"], "reserved")
        for config in ({"experiment": 1}, {"experiment": 2}):
            with self.assertRaises(BudgetError):
                reopened.reserve(config, quote(), resource_bounds_confirmed=True)

    def test_launch_completion_and_no_refund(self):
        identity = self.reserve()
        self.ledger.record_launch(identity, app_id="app-test", call_id="call-test")
        with self.assertRaises(BudgetError):
            self.ledger.record_launch(identity, app_id="app-test", call_id="call-test")
        before = self.ledger.snapshot()["committed_usd"]
        self.finish(identity)
        self.assertEqual(self.ledger.snapshot()["committed_usd"], before)
        with self.assertRaises(BudgetError):
            self.reserve()
        second = self.reserve({"experiment": 2})
        self.assertNotEqual(identity, second)
        with self.assertRaises(BudgetError):
            self.ledger.record_launch(second, app_id="app-test", call_id="call-test")

    def test_completion_requires_confirmed_termination_and_billing(self):
        identity = self.reserve()
        for values in (
            dict(resources_terminated=False, actual_billed_usd="1", billing_reference="invoice"),
            dict(resources_terminated=1, actual_billed_usd="1", billing_reference="invoice"),
            dict(resources_terminated=True, actual_billed_usd="NaN", billing_reference="invoice"),
            dict(resources_terminated=True, actual_billed_usd="1", billing_reference=""),
        ):
            with self.assertRaises(BudgetError):
                self.ledger.complete(identity, **values)
        self.assertEqual(self.ledger.snapshot()["reservations"][identity]["status"], "reserved")

    def test_safety_reserve_and_cumulative_limit(self):
        first = self.reserve(resource_quote=quote(fixed_cost_usd="100"))
        self.finish(first, billed="0")
        with self.assertRaises(BudgetError):
            self.reserve({"experiment": 2}, quote(fixed_cost_usd="100"))
        self.assertLess(Decimal(self.ledger.snapshot()["remaining_launch_allowance_usd"]), 180)
        self.assertEqual(len(self.ledger.snapshot()["reservations"]), 1)

    def test_exact_allowance_boundary(self):
        # Synthetic hourly rate: (1 + 1 + 1) * one hour * 1.1 = 3.30.
        exact_quote = quote(gpu_hour_usd=1, cpu_cores=1, cpu_core_hour_usd=1, memory_gib=1,
                            memory_gib_hour_usd=1, max_runtime_seconds=3600, max_idle_seconds=0,
                            max_attempts=1, storage_gib=0, storage_retention_seconds=0,
                            storage_gib_hour_usd=0, fixed_cost_usd=0)
        ledger = BudgetLedger(Path(self.temporary.name) / "small.json", total_cap_usd="4.30", safety_reserve_usd="1")
        identity = ledger.reserve({"exact": 1}, exact_quote, resource_bounds_confirmed=True)
        self.assertEqual(Decimal(ledger.snapshot()["remaining_launch_allowance_usd"]), 0)
        ledger.complete(identity, resources_terminated=True, actual_billed_usd=0, billing_reference="verified unused")
        with self.assertRaises(BudgetError):
            ledger.reserve({"other": 2}, exact_quote, resource_bounds_confirmed=True)

    def test_billed_overrun_is_recorded_and_blocks_new_work(self):
        identity = self.reserve()
        self.finish(identity, billed="205")
        snapshot = self.ledger.snapshot()
        self.assertEqual(snapshot["committed_usd"], "205")
        self.assertTrue(snapshot["over_reserved_allowance"])
        with self.assertRaises(BudgetError):
            self.reserve({"experiment": 2})

    def test_cap_cannot_be_reset_or_raised(self):
        for options in (
            {"total_cap_usd": "201"}, {"total_cap_usd": "199"}, {"safety_reserve_usd": "1"},
            {"safety_reserve_usd": "0"}, {"safety_reserve_usd": "200"}, {"total_cap_usd": float("nan")},
        ):
            with self.assertRaises(BudgetError):
                BudgetLedger(self.path, **options)

    def test_corruption_fails_closed(self):
        identity = self.reserve()
        original = self.ledger.snapshot()
        for corrupt in ("{", "null", "[]", '{"version": 999}'):
            self.path.write_text(corrupt)
            with self.assertRaises(BudgetError):
                self.ledger.snapshot()
        original["reservations"][identity]["reserved_usd"] = "0"
        self.path.write_text(json.dumps(original))
        with self.assertRaises(BudgetError):
            self.ledger.snapshot()

    def test_process_lock_prevents_racing_duplicate_reservations(self):
        context = multiprocessing.get_context("spawn")
        output = context.Queue()
        workers = [context.Process(target=competing_reservation, args=(str(self.path), output)) for _ in range(3)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=20)
            self.assertEqual(worker.exitcode, 0)
        self.assertEqual(sorted(output.get(timeout=2) for _ in workers), ["rejected", "rejected", "reserved"])
        self.assertEqual(len(self.ledger.snapshot()["reservations"]), 1)


if __name__ == "__main__":
    unittest.main()
