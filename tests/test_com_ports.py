"""Serial discovery uses the full PySerial HWID, including VID:PID fragments."""
from types import SimpleNamespace

import pytest

from evomachine.com_ports import get_port
from evomachine.bindings.binding_types import BindingType
from evomachine.peripherals.peripheralcontrollers import SerialPeripheralControllerConfig


@pytest.mark.parametrize("binding, hwid, device", [
    (BindingType.SYNCBOARD, "16C0:0483", "/dev/ttyACM0"),
    (BindingType.ASI_TIGER, "10C4:EA60", "/dev/ttyUSB0"),
    (BindingType.KWR103, "0416:5011", "/dev/ttyACM1"),
])
def test_controller_discovery_matches_vid_pid_inside_full_hwid(monkeypatch, binding, hwid, device):
    ports = [SimpleNamespace(device=device, hwid=f"USB VID:PID={hwid} SER=123 LOCATION=1-2")]
    monkeypatch.setattr("serial.tools.list_ports.comports", lambda: ports)
    config = SerialPeripheralControllerConfig(binding=binding, hwid=hwid.lower())
    assert config.resolve_port() == device


def test_discovery_rejects_ambiguous_boards_and_accepts_serial_fragment(monkeypatch):
    ports = [SimpleNamespace(device=f"/dev/ttyACM{i}", hwid=f"USB VID:PID=16C0:0483 SER={i}")
             for i in range(2)]
    monkeypatch.setattr("serial.tools.list_ports.comports", lambda: ports)
    with pytest.raises(RuntimeError, match="Multiple ports"):
        get_port("16C0:0483", "SyncBoard")
    assert get_port("16C0:0483 SER=1") == "/dev/ttyACM1"


def test_missing_board_reports_visible_ports(monkeypatch):
    port = SimpleNamespace(device="/dev/ttyUSB0", hwid="USB VID:PID=10C4:EA60")
    monkeypatch.setattr("serial.tools.list_ports.comports", lambda: [port])
    with pytest.raises(RuntimeError, match=r"Available ports: /dev/ttyUSB0.*10C4:EA60"):
        get_port("16C0:0483", "SyncBoard")


def test_discovery_repeats_enumeration_after_replug(monkeypatch):
    ports = []
    monkeypatch.setattr("serial.tools.list_ports.comports", lambda: ports)
    config = SerialPeripheralControllerConfig(binding=BindingType.SYNCBOARD, hwid="16C0:0483")
    with pytest.raises(RuntimeError, match="Available ports: none"):
        config.resolve_port()
    ports.append(SimpleNamespace(device="/dev/ttyACM2", hwid="USB VID:PID=16C0:0483 SER=123"))
    assert config.resolve_port() == "/dev/ttyACM2"
