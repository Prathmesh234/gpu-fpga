"""The card writer's safety checks (scripts/card/write_card.py): it may only
write a whole, external, removable disk on an SD or USB bus, 1-256 GB, that
the Mac does not boot from. Every other disk must be refused."""
import importlib.util
import os

HERE = os.path.dirname(__file__)
spec = importlib.util.spec_from_file_location("write_card", os.path.join(HERE, "..", "scripts", "card", "write_card.py"))
wc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wc)

GB = 1 << 30
CARD = {"DeviceIdentifier": "disk4", "WholeDisk": True, "Internal": False, "RemovableMedia": True,
        "Ejectable": True, "BusProtocol": "Secure Digital", "TotalSize": 32 * GB, "MediaName": "SD Card Reader"}


def refused(**change):
    info = dict(CARD, **change)
    return wc.check_target(info, "disk3", 800_000_000)


def test_a_card_may_be_written():
    assert refused() == []
    assert refused(BusProtocol="USB") == []                       # a USB card reader


def test_everything_else_is_refused():
    assert refused(Internal=True)                                 # the Mac's own SSD
    assert refused(DeviceIdentifier="disk3")                      # the boot disk
    assert refused(DeviceIdentifier="disk4s1", WholeDisk=False)   # a partition
    assert refused(ParentWholeDisk="disk3")                       # on the boot disk
    assert refused(RemovableMedia=False, Ejectable=False)         # fixed media
    assert refused(BusProtocol="Apple Fabric")                    # internal bus
    assert refused(BusProtocol="Thunderbolt")                     # an external SSD
    assert refused(TotalSize=2000 * GB)                           # an external hard disk
    assert refused(TotalSize=512 * 1024 * 1024)                   # too small for any card
    assert wc.check_target(dict(CARD, TotalSize=GB // 2 + GB // 2), "disk3", 2 * GB)   # smaller than the image


def test_missing_fields_count_as_unsafe():
    assert wc.check_target({"DeviceIdentifier": "disk4", "WholeDisk": True}, "disk3", 0)
