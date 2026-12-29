"""Backward-compatible re-export shim for cluster QoS control and fault profiles.

Canonical implementations live in :mod:`infrarig.components.cluster.control`.
"""

from infrarig.components.cluster.control import (
    fault_profile,
    fault_profile_report,
    qos_controller,
    qos_controller_report,
    qos_escalation_controller,
    qos_escalation_report,
    validate_fault_arm,
    validate_qos_signal,
)

__all__ = [
    "fault_profile",
    "fault_profile_report",
    "qos_controller",
    "qos_controller_report",
    "qos_escalation_controller",
    "qos_escalation_report",
    "validate_fault_arm",
    "validate_qos_signal",
]
