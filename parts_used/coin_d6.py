"""COIN-D6 360° LiDAR (WitMotion / Gouke Optronics) — background reader.

The LiDAR scans on its own as soon as it has power: the manual's start/stop
commands (AA 55 F0 0F / AA 55 F5 0A) are answered but ignored (measured
2026-11-30), so this only reads. A thread decodes the packets and keeps the
newest complete turn: ~400 points, ~10 turns a second, 230400 baud.

Packet (YDLIDAR style, little-endian, 10-byte header + 3 bytes per point):
  AA 55 | CT | LSN | FSA(2) | LSA(2) | CS(2) | LSN x (intensity, d_lo, d_hi)
  CT bit0 = first packet of a turn; angle = (FSA >> 1) / 64 deg, spread evenly
  up to LSA; distance mm = (d_hi << 8 | d_lo) >> 2, 0 = no echo (nearer than
  5 cm or beyond ~12 m); CS = XOR of the 16-bit header words and of every point
  (its intensity byte, then its distance word).
Angles grow clockwise seen from above; 0 = the LiDAR's own front, and
`front_deg` turns them so that 0 = where her camera looks.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Optional, Tuple

import numpy as np

try:
    import serial  # pyserial
except Exception:  # pragma: no cover
    serial = None

logger = logging.getLogger("LiDAR")

HEADER = b"\xaa\x55"
HEAD_LEN = 10
SILENT_WARN_S = 5.0          # connected but no bytes this long -> warn once
SECTORS = ("front", "front-right", "right", "back-right",
           "back", "back-left", "left", "front-left")


def decode_packet(p: bytes):
    """(ct, angles_deg, dist_m, intensity) of one whole packet, or None when its
    checksum is wrong. Angles are the LiDAR's own (0 = its front)."""
    ct, lsn = p[2], p[3]
    fsa = p[4] | p[5] << 8
    lsa = p[6] | p[7] << 8
    pts = np.frombuffer(p, dtype=np.uint8, offset=HEAD_LEN).reshape(lsn, 3)
    inten = pts[:, 0].astype(np.uint16)
    raw = pts[:, 1].astype(np.uint16) | (pts[:, 2].astype(np.uint16) << 8)
    check = 0x55AA ^ (ct | lsn << 8) ^ fsa ^ lsa ^ int(np.bitwise_xor.reduce(inten ^ raw))
    if check != (p[8] | p[9] << 8):
        return None
    a1, a2 = (fsa >> 1) / 64.0, (lsa >> 1) / 64.0
    if lsn > 1:
        ang = (a1 + ((a2 - a1) % 360.0) * np.arange(lsn) / (lsn - 1)) % 360.0
    else:
        ang = np.array([a1])
    return ct, ang, (raw >> 2) / 1000.0, pts[:, 0].copy()


class CoinD6:
    def __init__(self, port: str, baud: int = 230400, front_deg: float = 0.0):
        self.port = port
        self.baud = baud
        self.front_deg = float(front_deg)   # the LiDAR angle that points where the camera looks
        self._ser = None
        self._thread = None
        self._running = False
        self._lock = threading.Lock()
        self._scan = None                   # (time, angles_deg, dist_m, intensity), LiDAR angles
        self._bad = 0                       # packets with a wrong checksum
        self._rate = 0.0                    # complete turns per second

    # ------------------------------------------------------------------ public
    def start(self) -> bool:
        if serial is None or not self.port:
            logger.warning("LiDAR off (%s)", "no pyserial" if serial is None else "no serial port set")
            return False
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="lidar")
        self._thread.start()
        return True

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._close()

    @property
    def available(self) -> bool:
        """True while complete turns keep arriving."""
        s = self._scan
        return s is not None and time.time() - s[0] < 1.0

    def scan(self):
        """The newest complete turn as (time, angles_deg, dist_m, intensity), with
        0 deg = where her camera looks (clockwise), or None. dist 0 = no echo."""
        with self._lock:
            s = self._scan
        if s is None:
            return None
        t, ang, dist, inten = s
        return t, (ang - self.front_deg) % 360.0, dist, inten

    def nearest(self, from_deg: float, to_deg: float) -> Optional[Tuple[float, float]]:
        """The nearest echo between two angles (her front = 0, clockwise; the range
        may wrap past 0) as (distance_m, angle_deg), or None."""
        s = self.scan()
        if s is None:
            return None
        _, ang, dist, _ = s
        span = (to_deg - from_deg) % 360.0
        sel = (((ang - from_deg) % 360.0) <= span) & (dist > 0)
        if not sel.any():
            return None
        i = np.flatnonzero(sel)[int(np.argmin(dist[sel]))]
        return float(dist[i]), float(ang[i])

    def summary(self) -> str:
        """The nearest thing in each of 8 directions (for Telegram / the log)."""
        if not self.available:
            return "LiDAR: no data from %s" % self.port
        parts = []
        for k, name in enumerate(SECTORS):
            n = self.nearest(k * 45.0 - 22.5, k * 45.0 + 22.5)
            parts.append("%s %s" % (name, "%.2f m" % n[0] if n else "nothing"))
        st = self.status()
        return ("LiDAR, nearest thing per direction (front = where my camera looks): %s. "
                "%.1f turns/s, %d points per turn." % (", ".join(parts), st["turns_per_s"], st["points"]))

    def status(self) -> dict:
        s = self._scan
        return {"port": self.port, "connected": self._ser is not None,
                "turns_per_s": round(self._rate, 1),
                "points": 0 if s is None else int(len(s[1])),
                "bad_packets": self._bad,
                "age_s": None if s is None else round(time.time() - s[0], 2)}

    # ------------------------------------------------------------------ reader
    def _close(self):
        ser, self._ser = self._ser, None
        if ser is not None:
            try:
                ser.close()
            except Exception:
                pass

    def _loop(self):
        warned = False
        while self._running:
            if self._ser is None:
                try:
                    self._ser = serial.Serial(self.port, self.baud, timeout=0.2)
                    logger.info("LiDAR connected on %s", self.port)
                    warned = False
                except Exception as exc:
                    if not warned:
                        logger.warning("LiDAR not connected (%s): %s - retrying every 5 s", self.port, exc)
                        warned = True
                    time.sleep(5.0)
                    continue
            try:
                self._read()
            except Exception as exc:
                logger.warning("LiDAR read error: %s - reconnecting", exc)
                self._close()
                time.sleep(2.0)

    def _read(self):
        buf = bytearray()
        turn = None                          # packets of the turn being collected
        last_data, silent_warned, first = time.time(), False, True
        t_rate, n_rate = time.time(), 0
        while self._running:
            chunk = self._ser.read(2048)
            now = time.time()
            if not chunk:
                if now - last_data > SILENT_WARN_S and not silent_warned:
                    logger.warning("LiDAR connected but silent for %.0f s (no power?)", SILENT_WARN_S)
                    silent_warned = True
                continue
            last_data, silent_warned = now, False
            buf += chunk
            pos = 0
            while True:
                j = buf.find(HEADER, pos)
                if j < 0:                    # keep a half header for the next chunk
                    pos = len(buf) - 1 if buf.endswith(HEADER[:1]) else len(buf)
                    break
                if len(buf) - j < HEAD_LEN:
                    pos = j
                    break
                end = j + HEAD_LEN + 3 * buf[j + 3]
                if end > len(buf):
                    pos = j
                    break
                pkt = decode_packet(bytes(buf[j:end])) if buf[j + 3] else None
                if pkt is None:              # not a real packet start: look further
                    self._bad += 1
                    pos = j + 2
                    continue
                if pkt[0] & 1:               # a new turn starts: the previous one is complete
                    if turn:
                        self._publish(turn)
                        n_rate += 1
                        if first:
                            first = False
                            logger.info("LiDAR scanning: %d points per turn", len(self._scan[1]))
                    turn = []
                if turn is not None:         # (the cut turn before the first start is dropped)
                    turn.append(pkt)
                pos = end
            del buf[:pos]
            if now - t_rate >= 5.0:
                self._rate = n_rate / (now - t_rate)
                t_rate, n_rate = now, 0

    def _publish(self, turn):
        ang = np.concatenate([p[1] for p in turn])
        dist = np.concatenate([p[2] for p in turn])
        inten = np.concatenate([p[3] for p in turn])
        with self._lock:
            self._scan = (time.time(), ang, dist, inten)
