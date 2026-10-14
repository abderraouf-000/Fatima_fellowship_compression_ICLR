"""Fail-closed admission ledger for the shared USD 200 experiment allowance.

This is NOT a provider billing cap. Before reserving, the caller must independently
configure real cloud ceilings matching the quote (including container count,
resources, timeout, retries, idle lifetime and storage expiry). Record the durable
reservation BEFORE submitting a cloud job. A crash between those steps deliberately
blocks another launch: reconcile the existing job rather than submitting again.

Reservations are never refunded, even after a cheaper completed job. Completion
requires confirmed resource termination AND billed-cost reconciliation. This makes
the ledger conservative, not a replacement for measuring provider charges. Rates
have no defaults: pass verified prices and their source, not estimated placeholders.
The lock is for processes sharing a local POSIX filesystem, not distributed hosts.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_CEILING
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Iterator, Mapping


class BudgetError(ValueError):
    """Invalid quote, duplicate or unsafe reservation, or exhausted allowance."""


def _amount(value: Any, label: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        raise BudgetError(f"{label} must be a finite nonnegative number")
    try:
        amount = Decimal(str(value))
    except InvalidOperation as exc:
        raise BudgetError(f"{label} must be numeric") from exc
    if not amount.is_finite() or amount < 0:
        raise BudgetError(f"{label} must be finite and nonnegative")
    return amount


def _positive_integer(value: Any, label: str, *, zero_allowed: bool = False) -> int:
    if type(value) is not int or value < (0 if zero_allowed else 1):
        raise BudgetError(f"{label} must be {'nonnegative' if zero_allowed else 'positive'} integer")
    return value


def _nonempty(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise BudgetError(f"{label} must be a nonempty string")
    return value


def _canonical_config(config: Mapping[str, Any]) -> str:
    if not isinstance(config, Mapping) or not config:
        raise BudgetError("config must be a nonempty JSON object")

    def check(value: Any) -> None:
        if isinstance(value, dict):
            if any(not isinstance(key, str) for key in value):
                raise BudgetError("all configuration keys must be strings")
            for child in value.values():
                check(child)
        elif isinstance(value, list):
            for child in value:
                check(child)
        elif value is not None and type(value) not in (str, int, float, bool):
            raise BudgetError("config must contain only JSON values")

    plain = dict(config)
    check(plain)
    try:
        return json.dumps(plain, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise BudgetError("configuration is not finite JSON") from exc


def configuration_hash(config: Mapping[str, Any]) -> str:
    """Identity must include source/model/data revisions and the full run protocol."""
    return hashlib.sha256(_canonical_config(config).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ResourceQuote:
    """Worst-case stage envelope; rates are USD per listed unit-hour.

    max_attempts includes the initial attempt AND provider/preemption retries.
    max_containers is the total hard container ceiling, not a desired concurrency.
    max_runtime_seconds must bound the ENTIRE billed attempt, including startup;
    a function execution timeout alone generally does not establish this bound.
    runtime + idle is charged for every container on every attempt. A soft CPU
    throttle is not a hard billable resource bound. If any of these bounds cannot
    actually be enforced, reserve must not receive resource_bounds_confirmed=True.
    storage_gib covers all incremental volumes,
    caches and results over the bounded retention interval. fixed_cost_usd covers
    builds, startup, networking and other independently bounded ancillary costs.
    Include those services in the quote or do not launch. The fractional buffer
    applies to the entire subtotal; the ledger separately keeps an unspendable
    safety reserve. All rates/bounds must come from verified provider information.
    """

    gpu_count: int
    cpu_cores: Any
    memory_gib: Any
    max_runtime_seconds: int
    max_idle_seconds: int
    max_attempts: int
    max_containers: int
    gpu_hour_usd: Any
    cpu_core_hour_usd: Any
    memory_gib_hour_usd: Any
    storage_gib: Any
    storage_retention_seconds: int
    storage_gib_hour_usd: Any
    fixed_cost_usd: Any
    buffer_fraction: Any
    price_source: str
    resource_bounds_reference: str

    def __post_init__(self) -> None:
        for name in ("gpu_count", "max_idle_seconds", "storage_retention_seconds"):
            _positive_integer(getattr(self, name), name, zero_allowed=True)
        for name in ("max_runtime_seconds", "max_attempts", "max_containers"):
            _positive_integer(getattr(self, name), name)
        for name in (
            "cpu_cores", "memory_gib", "gpu_hour_usd", "cpu_core_hour_usd",
            "memory_gib_hour_usd", "storage_gib", "storage_gib_hour_usd",
            "fixed_cost_usd", "buffer_fraction",
        ):
            object.__setattr__(self, name, _amount(getattr(self, name), name))
        for name in ("price_source", "resource_bounds_reference"):
            _nonempty(getattr(self, name), name)
        if self.cpu_cores <= 0 or self.memory_gib <= 0:
            raise BudgetError("CPU and memory ceilings must be positive")
        if self.buffer_fraction <= 0:
            raise BudgetError("a positive quote buffer is required")
        for used, rate, label in (
            (self.gpu_count, self.gpu_hour_usd, "GPU"),
            (self.cpu_cores, self.cpu_core_hour_usd, "CPU"),
            (self.memory_gib, self.memory_gib_hour_usd, "memory"),
            (self.storage_gib, self.storage_gib_hour_usd, "storage"),
        ):
            if used and rate <= 0:
                raise BudgetError(f"positive {label} usage requires a positive verified rate")
        if self.storage_gib and not self.storage_retention_seconds:
            raise BudgetError("storage requires a bounded positive retention time")

    def worst_case_usd(self) -> Decimal:
        compute_hourly = (
            self.gpu_count * self.gpu_hour_usd
            + self.cpu_cores * self.cpu_core_hour_usd
            + self.memory_gib * self.memory_gib_hour_usd
        )
        compute = (
            compute_hourly * (self.max_runtime_seconds + self.max_idle_seconds)
            * self.max_attempts * self.max_containers / Decimal(3600)
        )
        storage = self.storage_gib * self.storage_gib_hour_usd * self.storage_retention_seconds / Decimal(3600)
        total = (compute + storage + self.fixed_cost_usd) * (1 + self.buffer_fraction)
        return total.quantize(Decimal("0.000001"), rounding=ROUND_CEILING)

    def to_dict(self) -> dict[str, Any]:
        return {key: str(value) if isinstance(value, Decimal) else value for key, value in asdict(self).items()}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class BudgetLedger:
    """One active stage at a time, permanent cost reservations, no launch retries.

    Re-instantiating cannot increase the stored cap or lower its reserve. Keep the
    one ledger in durable storage and share its path across every workflow entry.
    Do not copy it to independent launch hosts. No API here submits cloud jobs.
    """

    def __init__(self, path: str | Path, *, total_cap_usd: Any = "200", safety_reserve_usd: Any = "20") -> None:
        self.path = Path(path).resolve()
        self.cap = _amount(total_cap_usd, "total_cap_usd")
        self.reserve_margin = _amount(safety_reserve_usd, "safety_reserve_usd")
        if not 0 < self.cap <= Decimal("200"):
            raise BudgetError("total cap must be positive and cannot exceed USD 200")
        if not 0 < self.reserve_margin < self.cap:
            raise BudgetError("safety reserve must be positive and less than the cap")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock():
            if self.path.exists():
                self._read()
            else:
                self._write({
                    "version": 1,
                    "total_cap_usd": str(self.cap),
                    "safety_reserve_usd": str(self.reserve_margin),
                    "created_at": _utc_now(),
                    "reservations": {},
                })

    @contextmanager
    def _lock(self) -> Iterator[None]:
        with self.path.with_name(self.path.name + ".lock").open("a+") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _read(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text())
            if data["version"] != 1:
                raise BudgetError("unsupported ledger version")
            if _amount(data["total_cap_usd"], "stored cap") != self.cap or _amount(data["safety_reserve_usd"], "stored reserve") != self.reserve_margin:
                raise BudgetError("ledger cap/reserve differs; allowance cannot be reset")
            records = data["reservations"]
            if not isinstance(records, dict):
                raise BudgetError("invalid ledger reservations")
            for identity, record in records.items():
                if identity != configuration_hash(record["config"]):
                    raise BudgetError("configuration hash mismatch in ledger")
                if record["status"] not in ("reserved", "launched", "complete"):
                    raise BudgetError("invalid ledger state")
                quote = ResourceQuote(**record["quote"])
                if _amount(record["reserved_usd"], "reserved_usd") != quote.worst_case_usd():
                    raise BudgetError("reservation differs from verified quote")
                if record["status"] == "launched":
                    _nonempty(record["app_id"], "app_id")
                    _nonempty(record["call_id"], "call_id")
                if record["status"] == "complete":
                    if record["resources_terminated"] is not True:
                        raise BudgetError("completion missing termination confirmation")
                    _amount(record["actual_billed_usd"], "actual_billed_usd")
                    _nonempty(record["billing_reference"], "billing_reference")
            return data
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
            raise BudgetError("ledger missing or corrupt; reconcile it before launching") from exc

    def _write(self, data: Mapping[str, Any]) -> None:
        temporary: str | None = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent, prefix=self.path.name + ".", delete=False) as handle:
                temporary = handle.name
                json.dump(data, handle, sort_keys=True, indent=2, allow_nan=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
            temporary = None
            directory = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            if temporary is not None:
                os.unlink(temporary)

    @staticmethod
    def _committed(data: Mapping[str, Any]) -> Decimal:
        return sum((
            max(_amount(record["reserved_usd"], "reserved_usd"), _amount(record.get("actual_billed_usd", "0"), "actual_billed_usd"))
            for record in data["reservations"].values()
        ), Decimal(0))

    def snapshot(self) -> dict[str, Any]:
        with self._lock():
            data = self._read()
            committed = self._committed(data)
            data["committed_usd"] = str(committed)
            data["remaining_launch_allowance_usd"] = str(max(Decimal(0), self.cap - self.reserve_margin - committed))
            data["over_reserved_allowance"] = committed > self.cap - self.reserve_margin
            return data

    def reserve(self, config: Mapping[str, Any], quote: ResourceQuote, *, resource_bounds_confirmed: bool = False) -> str:
        """Persist first; returned identity may then be submitted exactly once.

        The boolean is the caller's explicit attestation, NOT verification by this
        library. An existing reservation must be reconciled, never auto-relaunched.
        """
        if resource_bounds_confirmed is not True:
            raise BudgetError("real platform resource ceilings must be confirmed first")
        if not isinstance(quote, ResourceQuote):
            raise BudgetError("a validated ResourceQuote is required")
        canonical = _canonical_config(config)
        identity = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        cost = quote.worst_case_usd()
        with self._lock():
            data = self._read()
            if identity in data["reservations"]:
                raise BudgetError("duplicate configuration, including reserved/ambiguous/completed work")
            if any(record["status"] != "complete" for record in data["reservations"].values()):
                raise BudgetError("an active or ambiguous reservation must be reconciled first")
            if self._committed(data) + cost > self.cap - self.reserve_margin:
                raise BudgetError("worst-case stage exceeds remaining allowance and safety reserve")
            data["reservations"][identity] = {
                "config": json.loads(canonical), "quote": quote.to_dict(),
                "reserved_usd": str(cost), "status": "reserved", "reserved_at": _utc_now(),
            }
            self._write(data)
        return identity

    def record_launch(self, identity: str, *, app_id: str, call_id: str) -> None:
        _nonempty(app_id, "app_id")
        _nonempty(call_id, "call_id")
        with self._lock():
            data = self._read()
            record = data["reservations"].get(identity)
            if record is None or record["status"] != "reserved":
                raise BudgetError("launch requires exactly one existing, unlaunched reservation")
            if any(other.get("call_id") == call_id for other in data["reservations"].values()):
                raise BudgetError("call ID already recorded")
            record.update(status="launched", app_id=app_id, call_id=call_id, launched_at=_utc_now())
            self._write(data)

    def complete(self, identity: str, *, resources_terminated: bool, actual_billed_usd: Any, billing_reference: str) -> None:
        """Reconcile a stopped/completed or proven-never-launched stage; no refund.

        Persist any billed overrun truthfully, even if it exceeds the reservation.
        The resulting committed cost blocks further spending; report the breach.
        """
        if resources_terminated is not True:
            raise BudgetError("all bounded stage resources must be confirmed terminated")
        actual = _amount(actual_billed_usd, "actual_billed_usd")
        _nonempty(billing_reference, "billing_reference")
        with self._lock():
            data = self._read()
            record = data["reservations"].get(identity)
            if record is None or record["status"] == "complete":
                raise BudgetError("unknown or already reconciled reservation")
            record.update(
                status="complete", resources_terminated=True, actual_billed_usd=str(actual),
                billing_reference=billing_reference, completed_at=_utc_now(),
            )
            self._write(data)
