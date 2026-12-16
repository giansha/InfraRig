"""Copy this file into a user workspace. No registry edits or MoE model needed."""

from infragym.library import GPU, NodeSpec, Workspace, node, replay
from infragym.library.blocks import host_thread, operator_source, roofline_op


def operator_stream(machine_spec, *, jobs, cycles, streams=1, rank=0):
    w = Workspace(stages=["submit", "compute"], overlap=["submit", "compute"])
    machine = w.add("n0", node(machine_spec))
    dev = machine.devices[rank]

    source = w.add("source", operator_source())
    cpu = w.add("thread", host_thread(machine.host, cycles=cycles), scope="cpu0")
    op = w.add(
        "device",
        roofline_op(dev.compute(), dev.memory(), streams=streams),
        scope=f"gpu{rank}",
    )
    w.connect(source["send"], cpu["work"])
    w.connect(cpu["submitted"], op["work"])
    w.connect(op["done"], source["result"])
    for arrival, name, flops, size in jobs:
        w.send(arrival, source["arrive"], [name, flops, size])
    return w.compile()


if __name__ == "__main__":
    machine = NodeSpec(devices=(GPU(compute=6, memory=100),), host=1, local=50, tx=10, rx=10)
    model = operator_stream(machine, jobs=[(0, "a", 24, 6), (0, "b", 12, 3)], cycles=2, streams=2)
    print(replay(model)["actor_reports"]["source"])
