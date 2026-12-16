"""A cache indexes externally allocated slots without granting access itself."""

import pytest

import infrarig as g
from infrarig.components.device.cache import Entry, SlotCache

REF = g.ObjectRef("host", 0, 1)


def test_publication_controls_hits_and_released_reader_still_protects_inflight_work():
    def react(state, event, view):
        cache, lease = state
        match event:
            case g.Message(payload="fill"):
                return state, (g.Acquire(("fill", 0), (g.Allocate("host", 4),)),)
            case g.Granted(("fill", 0), (ref,), (write,)):
                cache = cache.install("prefix", ref, version=3, units=4)
                assert cache.lookup("prefix", view) is None
                assert cache.evict("prefix", view) == (cache, None)
                return (cache, None), (g.Publish(ref, 3, ("worker",), delay=2), g.Release(write))
            case g.Message(payload="probe"):
                assert view.pool("host").free == 0
                assert cache.lookup("prefix", view) is None
                assert cache.lookup("other", view) is None
                assert cache.evict("other", view) == (cache, None)
            case g.Message(payload="read"):
                hit = cache.lookup("prefix", view)
                assert hit == Entry(REF, 3, 4)
                return state, (g.Acquire(("read", 0), (g.Borrow(hit.ref),)),)
            case g.Granted(("read", 0), (), (read,)):
                return (cache, read), (g.Start("dma", g.Fixed(4), (read,), ((REF, 3),)),)
            case g.Message(payload="release"):
                return (cache, None), (g.Release(lease),)
            case g.Message(payload="busy"):
                assert view.object(REF).reader_count == 1
                assert cache.evict("prefix", view) == (cache, None)
            case g.Finished("dma", "COMPLETED"):
                cache, retire = cache.evict("prefix", view)
                assert retire == g.Retire(REF)
                return (cache, None), (retire,)
            case _:
                pytest.fail(f"unexpected event: {event}")
        return state, ()

    sim = g.Simulation(pools={"host": 4})
    sim.component("worker", react, initial=(SlotCache(), None), pools=("host",))
    for t, action in enumerate(("fill", "probe", "read", "release", "busy")):
        sim.send(t, "worker", action)
    result = sim.run()
    assert result.spans == (g.Span("dma", 2, 6, "COMPLETED"),)
    assert not result.states["worker"][0].entries
    assert result.capacity[0][0][1].free == 4


def test_owner_retirement_can_beat_a_same_microstep_hit_without_granting_access():
    def owner(cache, event, view):
        if isinstance(event, g.Granted):
            return cache.install("k", REF, 1, 1), (
                g.Publish(REF, 1, ("owner", "reader")),
                g.Release(event.leases[0]),
            )
        if event.payload == "new":
            return cache, (g.Acquire(("slot", 0), (g.Allocate("host"),)),)
        cache, retire = cache.evict("k", view)
        return cache, (retire,)

    def peer(cache, event, view):
        if isinstance(event, g.Message):
            assert cache.evict("k", view) == (cache, None)
            hit = cache.lookup("k", view)
            if view.actor == "hidden":
                assert hit is None
                return cache, ()
            assert hit == Entry(REF, 1, 1)
            return cache, (g.Acquire(("read", 0), (g.Borrow(hit.ref),)),)
        return event, ()

    sim = g.Simulation(pools={"host": 1})
    sim.component("owner", owner, initial=SlotCache(), pools=("host",))
    index = SlotCache().install("k", REF, 1, 1)
    sim.component("reader", peer, initial=index, pools=("host",))
    sim.component("hidden", peer, initial=index)
    sim.send(0, "owner", "new")
    for actor in ("owner", "reader", "hidden"):
        sim.send(1, actor, "try")
    result = sim.run()
    assert result.states["reader"] == g.Denied(("read", 0), "STALE")
    assert not result.states["owner"].entries


def test_stale_index_is_pruned_without_retiring_the_next_generation():
    def react(cache, event, view):
        if isinstance(event, g.Message):
            return cache, (g.Acquire(("old", 0), (g.Allocate("host"),)),)
        if event.attempt == ("old", 0):
            return cache.install("old", REF, 1, 1), (
                g.Release(event.leases[0]),
                g.Retire(REF),
                g.Acquire(("new", 0), (g.Allocate("host"),)),
            )
        new = event.allocations[0]
        assert new == g.ObjectRef("host", 0, 2)
        cache = cache.install("new", new, 1, 1)
        assert cache.lookup("old", view) is None
        pruned, effect = cache.evict("old", view)
        assert effect is None
        assert pruned.entries == (("new", Entry(new, 1, 1)),)
        return pruned, (g.Release(event.leases[0]),)

    sim = g.Simulation(pools={"host": 1})
    sim.component("owner", react, initial=SlotCache(), pools=("host",))
    sim.send(0, "owner", "new")
    result = sim.run()
    assert result.capacity[0][0][1].allocated == 1


def test_install_does_not_mutate_old_index_or_implicitly_replace_an_allocation():
    empty = SlotCache()
    cache = empty.install("prefix", REF, 0, 1)
    assert not empty.entries
    assert cache.entries
    with pytest.raises(ValueError):
        cache.install("prefix", g.ObjectRef("host", 1, 1), 1, 1)


@pytest.mark.parametrize(
    "key,ref,version,units",
    [("", REF, 1, 1), ("k", None, 1, 1), ("k", REF, -1, 1), ("k", REF, 1, 0), ("k", REF, 1, True)],
)
def test_invalid_entries_are_rejected(key, ref, version, units):
    with pytest.raises(ValueError):
        SlotCache().install(key, ref, version, units)
