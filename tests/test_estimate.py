from patentagent.config import load_config
from patentagent.estimate import plan_cost


def test_full_plan_is_within_provider_caps():
    plan = plan_cost(load_config())
    for provider, amount in plan["usd_by_provider"].items():
        assert amount <= float(plan["caps"][provider])
    assert plan["n_patents"] == 30
    assert plan["iterations"] == 30


def test_smoke_plan_is_under_one_dollar():
    config = load_config()
    plan = plan_cost(config, n_patents=len(config["data"]["domains"]), iters=int(config["smoke"]["iterations"]))
    assert plan["usd_total"] < 1.0
