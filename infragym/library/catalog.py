"""Finite, explicit model choices. No code, import paths or formulas come from JSON."""

import re
from dataclasses import dataclass
from fractions import Fraction

from infragym.assembly import ComponentType, Model, Port
from infragym.components.overlap import overlap_window, validate_window
from infragym.components.sequence import pair_sequence
from infragym.pipeline import components as pipeline_components


@dataclass(frozen=True)
class _Card:
    block: ComponentType
    family: str
    provides: tuple[str, ...]
    assumptions: str
    needs: tuple[str, ...] = ()


def _duration(n):
    if type(n) is int and n >= 0:
        return n
    if isinstance(n, str) and re.fullmatch(r"[0-9]+/[1-9][0-9]*", n):
        return Fraction(n)
    raise ValueError("expected nonnegative integer or exact p/q ns")


def _window(parameter=None):
    def build(ctx):
        if set(ctx.params) != ({parameter} if parameter else set()):
            raise ValueError(f"unexpected parameters for {ctx.actor}, expected {parameter!r}")
        parts = ()
        if parameter:
            raw = ctx.params[parameter]
            pairs = [[0, raw]] if parameter == "tail_ns" else raw
            if (
                not isinstance(pairs, list)
                or not pairs
                or any(not isinstance(pair, list) or len(pair) != 2 for pair in pairs)
            ):
                raise ValueError("expected a nonempty list of [gap_ns, active_ns]")
            parts = tuple((_duration(gap), _duration(active)) for gap, active in pairs)
            if not all(active for _, active in parts):
                raise ValueError("expected positive active duration")
        return overlap_window(ctx.resources["link"], parts)

    return ComponentType(
        build,
        inputs={"dispatch": Port("job@1", "id,ns,B,ns", validate=validate_window)},
        outputs={"credit": Port("credit@1", "id")},
        requires={"link": ("flow", "B/ns")},
        costs=("prepare", "transfer", "compute"),
    )


def _sequence(ctx):
    for output in ("first", "second"):
        if ctx.targets[output] != ctx.sources[output + "_done"]:
            raise ValueError("phase feedback must come from its dispatch target")
    pairs = ctx.params.get("pairs")
    if set(ctx.params) != {"pairs"} or not isinstance(pairs, list) or not pairs:
        raise ValueError("expected nonempty pairs")
    jobs = []
    ids = set()
    for pair in pairs:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("expected two jobs per pair")
        for raw in pair:
            if not isinstance(raw, list) or len(raw) != 4:
                raise ValueError("expected [id, prepare_ns, bytes, compute_ns]")
            name, prep, size, compute = raw
            job = (name, _duration(prep), size, _duration(compute))
            validate_window(job)
            if name in ids:
                raise ValueError("duplicate job id")
            ids.add(name)
            jobs.append(job)
    return pair_sequence(tuple(jobs))


def _cards():
    base = pipeline_components()
    limit = "One outstanding job, private compute stream, transfer after host preparation. "
    common = ("shared_link", "compute_transfer_overlap")
    post = (*common, "post_submit_compute")
    credit = Port("credit@1", "id")
    job = Port("job@1", "id,ns,B,ns")
    sequence = ComponentType(
        _sequence,
        inputs={
            "begin": Port("begin@1", "signal", external=True),
            "first_done": credit,
            "second_done": credit,
        },
        outputs={"first": job, "second": job},
    )
    # Declaration order within each family is coarse to fine.
    return {
        "pair_sequence@1": _Card(
            sequence,
            "sequence",
            ("ordered_pairs",),
            "Serial pairs of [id, prepare_ns, bytes, compute_ns].",
            ("pairs",),
        ),
        "admission@1": _Card(
            base["admission@1"], "admission", ("credit",), "Finite window.", ("window",)
        ),
        "staging@1": _Card(
            base["staging@1"],
            "staging",
            ("shared_link", "visibility"),
            "Bounded slots with consumption acknowledgement.",
        ),
        "compute@1": _Card(
            base["compute@1"], "compute", ("engine_leases",), "Fixed cost after visibility."
        ),
        "fork_join@1": _Card(
            _window(), "overlap", common, limit + "All compute eligible immediately."
        ),
        "submit_tail@1": _Card(
            _window("tail_ns"),
            "overlap",
            post,
            limit + "On transfer, move one compute suffix after preparation.",
            ("tail_ns",),
        ),
        "submit_burst@1": _Card(
            _window("segments_ns"),
            "overlap",
            (*post, "launch_gaps"),
            limit + "On transfer, move a list of [gap, active] pairs after preparation.",
            ("segments_ns",),
        ),
    }


def components():
    """Assembly registry, including the existing bounded pipeline."""
    return {name: card.block for name, card in _cards().items()}


def describe():
    """JSON-safe descriptions share the actual port, binding and cost declarations."""

    def ports(mapping):
        return {
            name: {key: value for key, value in vars(port).items() if key != "validate"}
            for name, port in mapping.items()
        }

    return {
        name: dict(
            family=card.family,
            provides=card.provides,
            needs=card.needs,
            assumptions=card.assumptions,
            requires=card.block.requires,
            costs=card.block.costs,
            inputs=ports(card.block.inputs),
            outputs=ports(card.block.outputs),
        )
        for name, card in _cards().items()
    }


def refine(model: Model, actor: str, required, evidence, *, extra=None) -> Model:
    """Smallest same-family upgrade satisfying a set of required observations.

    Extra trusted types may supply surrounding actors, never override built-ins.
    Only the chosen actor's type and local parameters may change.
    """
    cards = _cards()
    registry = components()
    if extra:
        if registry.keys() & extra.keys():
            raise ValueError("cannot shadow a catalog component")
        registry.update(extra)
    model.build(registry)
    doc = model.document
    spec = doc["components"].get(actor)
    if not spec or spec["type"] not in cards:
        raise ValueError(f"{actor!r} is not an installed catalog actor")
    current = cards[spec["type"]]
    wanted = set(required).union(current.provides)
    if wanted <= set(current.provides):
        return model
    options = []
    for name, card in cards.items():
        if current.family != card.family or not wanted.issubset(card.provides):
            continue
        old, new = current.block, card.block
        if (old.inputs, old.outputs, old.requires, old.costs) != (
            new.inputs,
            new.outputs,
            new.requires,
            new.costs,
        ):
            raise ValueError("incompatible replacement boundary")
        missing = set(card.needs).difference(evidence)
        if missing:
            options.append((name, sorted(missing)))
            continue
        spec.update(type=name, params={k: evidence[k] for k in card.needs})
        result = Model(doc)
        result.build(registry)
        return result
    if options:
        raise ValueError(f"missing evidence for {actor}: {options}")
    raise ValueError(f"unsupported observations for {actor}: {sorted(wanted)}")
