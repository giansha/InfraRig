"""Replay a built-in graph without an agent. Output one exact JSON report."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

from infrarig.analysis import (
    export_dot,
    export_mermaid,
    export_profile_svg,
    write_perfetto_trace,
)
from infrarig.assembly import Model
from infrarig.core.schedulers import HeapScheduler, SimPyScheduler
from infrarig.library.runner import replay_with_artifacts
from infrarig.pipeline import BUILTINS, with_policy


def _exact(value):
    if isinstance(value, Fraction):
        return value.numerator if value.denominator == 1 else str(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--backend", choices=("heap", "simpy"), default="heap")
    parser.add_argument("--policy", choices=BUILTINS, help="replace all queue policies")
    parser.add_argument(
        "--save-model", type=Path, help="write the effective manifest after success"
    )
    parser.add_argument(
        "--export-trace", type=Path, help="write Perfetto / Chrome Trace JSON to path"
    )
    parser.add_argument(
        "--export-mermaid", type=Path, help="write hierarchical Mermaid flowchart to path"
    )
    parser.add_argument(
        "--export-dot", type=Path, help="write hierarchical Graphviz DOT topology to path"
    )
    parser.add_argument(
        "--export-svg", type=Path, help="write pure-SVG timeline swimlane chart to path"
    )
    parser.add_argument(
        "--collapse",
        action="append",
        default=[],
        help="collapse a @subsystem path in topology exports (repeatable)",
    )
    parser.add_argument(
        "--show-resources",
        choices=("bound", "shared", "all", "none"),
        default="bound",
        help="which physical resources to show in Mermaid/DOT exports (default: bound)",
    )
    args = parser.parse_args()
    try:
        model = Model.load(args.model)
        if args.policy:
            model = with_policy(model, args.policy)
            if not any(
                spec.get("type") == "admission@1" for spec in model.document["components"].values()
            ):
                raise ValueError("--policy requires an admission@1 component")
        scheduler = HeapScheduler if args.backend == "heap" else SimPyScheduler
        artifacts = replay_with_artifacts(
            model, scheduler=scheduler, trace=args.export_trace is not None
        )
        report = artifacts["report"]
        if args.save_model:
            model.save(args.save_model)
        if args.export_trace:
            write_perfetto_trace(
                args.export_trace,
                artifacts["result"].spans,
                artifacts["scopes"],
                trace_records=artifacts["trace"],
                progress=artifacts["progress"],
            )
        if args.export_mermaid:
            args.export_mermaid.write_text(
                export_mermaid(
                    model.document, collapse=args.collapse, show_resources=args.show_resources
                ),
                encoding="utf-8",
            )
        if args.export_dot:
            args.export_dot.write_text(
                export_dot(
                    model.document, collapse=args.collapse, show_resources=args.show_resources
                ),
                encoding="utf-8",
            )
        if args.export_svg:
            args.export_svg.write_text(
                export_profile_svg(
                    artifacts["result"].spans,
                    artifacts["scopes"],
                    title=args.model.name,
                ),
                encoding="utf-8",
            )
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        parser.error(str(error))
    print(json.dumps(report, default=_exact, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
