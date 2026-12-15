"""Read runs/ and write results/."""

from patentagent.analysis.common import MissingInputs, write_numbers
from patentagent.analysis.e1_reproduction import run_e1
from patentagent.analysis.e2_outside_eval import run_e2
from patentagent.analysis.e3_workload import run_e3
from patentagent.analysis.e4_efficiency import run_e4


def run_all(run_dir, results_dir, config, root):
    results_dir.mkdir(parents=True, exist_ok=True)
    numbers = {"run_id": run_dir.name}
    for name, function in (
        ("e1", run_e1),
        ("e2", run_e2),
        ("e3", run_e3),
        ("e4", run_e4),
    ):
        try:
            numbers[name] = function(run_dir, results_dir, config, root)
            print(f"Wrote {name}")
        except MissingInputs as exc:
            print(f"SKIP {name}: {exc}")
            numbers[name] = {"skipped": str(exc)}
    write_numbers(results_dir, numbers)
    return numbers
