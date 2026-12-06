"""A hard execution envelope, not a measured completion estimate."""
from decimal import Decimal

def quote(rates,hours=6,workers=6):
 hourly=Decimal(rates['gpu_hour_cost_a100_80gb'])+4*Decimal(rates['cpu_hour_cost'])+128*Decimal(rates['mem_gib_hour_cost'])
 # Reserve startup allowance too, even though CPU/GPU billing starts later in some paths.
 compute=hourly*workers*(Decimal(hours)+Decimal(600)/3600)
 return {'workers':workers,'gpu':'A100-80GB','cpu_per_worker':4,'ram_gib_per_worker':128,
         'runtime_seconds_per_worker':hours*3600,'startup_seconds_per_worker':600,
         'hourly_per_worker_usd':str(hourly),'compute_ceiling_usd':str(compute),
         'completion_guaranteed':False,'eta':'unmeasured'}
