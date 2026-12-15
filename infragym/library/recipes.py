"""Reusable subgraphs that compile to ordinary editable assembly documents."""

from infragym.assembly import Model


def paired_windows(pairs, *, workers, link, capacity, metadata=None) -> Model:
    """Two alternating workers with one common link and serial credit feedback."""
    if (
        not isinstance(workers, (list, tuple))
        or len(workers) != 2
        or not all(isinstance(name, str) and name for name in workers)
        or len({"driver", *workers}) != 3
    ):
        raise ValueError("expected two distinct worker names other than driver")
    return Model(
        {
            "version": 1,
            "metadata": metadata or {},
            "resources": {link: {"kind": "flow", "unit": "B/ns", "capacity": capacity}},
            "costs": {name: ["prepare", "transfer", "compute"] for name in workers},
            "components": {
                "driver": {
                    "type": "pair_sequence@1",
                    "scope": workers[0],
                    "params": {"pairs": pairs},
                },
                **{
                    name: {"type": "fork_join@1", "scope": name, "bind": {"link": link}}
                    for name in workers
                },
            },
            "links": [
                ["driver.first", f"{workers[0]}.dispatch"],
                [f"{workers[0]}.credit", "driver.first_done"],
                ["driver.second", f"{workers[1]}.dispatch"],
                [f"{workers[1]}.credit", "driver.second_done"],
            ],
            "inputs": [{"at_ns": 0, "to": "driver.begin", "payload": None}],
        }
    )
