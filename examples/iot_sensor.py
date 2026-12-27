"""A small device sends its readings to a GENESIS server and gets the next values predicted.

Runs anywhere Python 3 runs (a Raspberry Pi, a gateway next to the sensors), with the standard library only.
GENESIS itself runs on a computer or a server on the same network:

    genesis start --host 0.0.0.0 --allow-host genesis.lan        # on the server
    GENESIS_URL=http://genesis.lan:8766 GENESIS_TOKEN=... python examples/iot_sensor.py

The token is a user token from the GENESIS policy (`genesis admin token --name sensor --role user`). Replace
``read_sensor`` with the real sensor. GENESIS answers only when a rule explains every reading sent, and says so
otherwise: a device should treat ``next: null`` as "no reliable prediction".
"""

import json
import os
import time
import urllib.request

URL = os.environ.get("GENESIS_URL", "http://127.0.0.1:8766")
TOKEN = os.environ.get("GENESIS_TOKEN", "")


def read_sensor(t: int) -> int:
    """Stand-in for a real sensor: a counter that grows by 3 each minute."""
    return 20 + 3 * t


def ask_genesis(readings: list, k: int = 3) -> dict:
    req = urllib.request.Request(URL + "/api/v1/sequence", data=json.dumps({"terms": readings, "k": k}).encode(),
                                 headers={"Content-Type": "application/json",
                                          **({"Authorization": f"Bearer {TOKEN}"} if TOKEN else {})})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)


def main(rounds: int = 8, period: float = 1.0) -> None:
    readings = []
    for t in range(rounds):
        readings.append(read_sensor(t))
        if len(readings) >= 6:
            answer = ask_genesis(readings)
            print(f"readings {readings[-3:]} -> next {answer['next']} ({(answer['rule'] or {}).get('family')})")
        time.sleep(period)


if __name__ == "__main__":
    main()
