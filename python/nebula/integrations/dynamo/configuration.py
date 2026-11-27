"""Nebula routing names and configuration, discovered by Dynamo's CLI."""
from functools import partial


def _router_config(name, config):
    from dynamo.llm import KvRouterConfig, RouterConfig, RouterMode

    return RouterConfig(
        RouterMode.RoundRobin,
        KvRouterConfig(**config.kv_router_kwargs()),
        routing_extension=name,
        **config.router_kwargs(),
    )


def router_modes():
    return {
        name: partial(_router_config, name)
        for name in (
            "pic_scatter_rr",
            "pic_scatter_lpt",
            "pic_transfer_rr",
            "pic_transfer_lpt",
            "pic_transfer_locality",
            "pic_scatter_locality",
            "pic_dynamic_sched",
        )
    }
