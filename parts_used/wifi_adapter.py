"""WiFi assistant helpers.

Talks to wpa_supplicant over its control socket (/run/wpa_supplicant/<iface>,
group netdev, which the service user is in): no sudo, and the password never
appears on a command line. Joining a network is a TRY: if it fails she returns
to her previous networks, so a wrong password can't lock out a WiFi-only Pi.
Runtime only -- after a reboot she uses the networks saved in netplan.
"""

from __future__ import annotations

import hashlib
import logging
import os
import socket
import threading
import time
from typing import List, Optional

logger = logging.getLogger("WiFi")

WPA_RUN = "/run/wpa_supplicant"


def is_online(timeout: float = 3.0) -> bool:
    """True if the internet is reachable (DNS to a public resolver)."""
    # Use a per-call timeout; do NOT touch the global default socket timeout
    # (socket.setdefaulttimeout would apply to every socket in the app).
    for host in ("1.1.1.1", "8.8.8.8"):
        try:
            with socket.create_connection((host, 53), timeout=timeout):
                return True
        except Exception:
            continue
    return False


def wifi_iface() -> Optional[str]:
    """The built-in radio's name. It comes up as wlan0 OR wlan1 (rename race,
    bug_052), so take the wlan* that has a wpa_supplicant control socket. The
    USB dongle (wlx..., the RobotNet access point) is never used."""
    try:
        names = sorted(os.listdir(WPA_RUN))
    except OSError:
        return None
    for name in names:
        if name.startswith("wlan") and os.path.exists("/sys/class/net/" + name):
            return name
    return None


def available() -> bool:
    return wifi_iface() is not None


class _Wpa:
    """Minimal wpa_supplicant control-socket client (what wpa_cli does)."""

    def __init__(self, iface: str, timeout: float = 5.0):
        self.local = "/tmp/stella_wpa_%d_%d" % (os.getpid(), threading.get_ident())
        try:
            os.unlink(self.local)
        except FileNotFoundError:
            pass
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.sock.bind(self.local)
        self.sock.settimeout(timeout)
        self.sock.connect(os.path.join(WPA_RUN, iface))

    def cmd(self, text: str) -> str:
        self.sock.send(text.encode())
        return self.sock.recv(16384).decode(errors="replace").strip()

    def status(self) -> dict:
        return dict(line.split("=", 1) for line in self.cmd("STATUS").splitlines() if "=" in line)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.sock.close()
        try:
            os.unlink(self.local)
        except OSError:
            pass


def scan() -> List[str]:
    """Return nearby WiFi SSIDs (best-effort). Empty if WiFi can't be managed."""
    iface = wifi_iface()
    if not iface:
        logger.info("No managed WiFi interface found")
        return []
    try:
        with _Wpa(iface) as w:
            w.cmd("SCAN")
            time.sleep(3)
            lines = w.cmd("SCAN_RESULTS").splitlines()[1:]
        seen, out = set(), []
        for line in lines:                       # bssid / freq / signal / flags / ssid
            parts = line.split("\t")
            s = parts[4].strip() if len(parts) >= 5 else ""
            if s and s not in seen:
                seen.add(s)
                out.append(s)
        return out[:25]
    except Exception as exc:
        logger.warning("wifi scan error: %s", exc)
        return []


def _unescape(s: str) -> str:
    out, i = [], 0
    while i < len(s):
        if s[i] == '\\' and i + 1 < len(s):
            out.append(s[i + 1]); i += 2
        else:
            out.append(s[i]); i += 1
    return ''.join(out)


def parse_wifi_qr(data: str):
    """Parse a standard Wi-Fi QR payload 'WIFI:S:ssid;T:WPA;P:pass;;'.
    Returns (ssid, password) or None."""
    if not data or not data.upper().startswith('WIFI:'):
        return None
    body = data[5:]
    parts, cur, i = [], '', 0
    while i < len(body):                     # split on UNescaped ';'
        if body[i] == '\\' and i + 1 < len(body):
            cur += body[i:i + 2]; i += 2; continue
        if body[i] == ';':
            parts.append(cur); cur = ''; i += 1; continue
        cur += body[i]; i += 1
    if cur:
        parts.append(cur)
    ssid = pw = ''
    for p in parts:
        if not p:
            continue
        k, _, v = p.partition(':')
        if k.upper() == 'S':
            ssid = _unescape(v)
        elif k.upper() == 'P':
            pw = _unescape(v)
    return (ssid, pw) if ssid else None


def _qr_decoder():
    """WeChat's detector (OpenCV contrib) finds small/blurred codes better and
    faster (~15 ms) than the plain QRCodeDetector, which is the fallback."""
    import cv2
    try:
        wechat = cv2.wechat_qrcode_WeChatQRCode()
        return lambda img: list(wechat.detectAndDecode(img)[0])
    except Exception:
        plain = cv2.QRCodeDetector()
        return lambda img: [plain.detectAndDecode(img)[0]]


def read_wifi_qr(camera_manager, timeout: float = 25.0):
    """Watch the camera for a Wi-Fi QR code and return (ssid, password).

    Works fully offline (no internet needed) — ideal for onboarding when Wi-Fi
    is down. Every 3rd try uses the high-res frame (a code held further away).
    Returns None if nothing is decoded within *timeout* seconds.
    """
    try:
        decode = _qr_decoder()
    except Exception:
        return None
    end = time.time() + timeout
    n = 0
    while time.time() < end:
        f = camera_manager.get_latest_frame() if camera_manager else None
        n += 1
        img = getattr(f, 'hires', None) if n % 3 == 0 else None
        if img is None:
            img = getattr(f, 'image', None)
        if img is not None:
            try:
                found = decode(img)
            except Exception:
                found = []
            for data in found:
                res = parse_wifi_qr(data) if data else None
                if res:
                    logger.info("Wi-Fi QR read: network %r", res[0])   # never the password
                    return res
        time.sleep(0.15)
    return None


def _psk(ssid: str, password: str) -> Optional[str]:
    """WPA passphrase -> the 64-hex PSK wpa_supplicant stores (no quoting
    problems with any character). None if it can't be a WPA password."""
    if len(password) == 64 and all(c in "0123456789abcdefABCDEF" for c in password):
        return password.lower()                  # already a raw PSK
    if not 8 <= len(password) <= 63:
        return None
    return hashlib.pbkdf2_hmac("sha1", password.encode(), ssid.encode(), 4096, 32).hex()


def _forget(w: _Wpa, nid: str) -> None:
    """Drop the network we just tried and go back to the saved ones."""
    w.cmd("REMOVE_NETWORK " + nid)
    w.cmd("ENABLE_NETWORK all")
    w.cmd("REASSOCIATE")


def join(ssid: str, password: str = "", wait: float = 25.0) -> str:
    """Switch to *ssid* now and check the internet. Returns 'online',
    'no_internet', 'failed' (back on the previous network), 'bad_password'
    (not a valid WPA password) or 'unavailable'."""
    iface = wifi_iface()
    if not ssid or not iface:
        return "unavailable"
    psk = _psk(ssid, password) if password else None
    if password and psk is None:
        return "bad_password"
    try:
        with _Wpa(iface) as w:
            nid = w.cmd("ADD_NETWORK")
            if not nid.isdigit():
                return "failed"
            ok = all(w.cmd(c) == "OK" for c in (
                "SET_NETWORK %s ssid %s" % (nid, ssid.encode().hex()),
                ("SET_NETWORK %s psk %s" % (nid, psk)) if psk else
                ("SET_NETWORK %s key_mgmt NONE" % nid),
                "SET_NETWORK %s scan_ssid 1" % nid,      # also finds a hidden network
                "SELECT_NETWORK " + nid))                 # this one only, for the try
            joined = False
            end = time.time() + wait
            while ok and time.time() < end:
                st = w.status()
                if st.get("wpa_state") == "COMPLETED" and st.get("id") == nid:
                    joined = True
                    break
                time.sleep(0.5)
            if not joined:
                logger.warning("wifi: could not join %r — back to the saved networks", ssid)
                _forget(w, nid)
                return "failed"
            # Keep the saved networks as fallbacks (she stays on the new one
            # while it works, and drops back if it disappears).
            w.cmd("ENABLE_NETWORK all")
    except Exception as exc:
        logger.warning("wifi join error: %s", exc)
        return "failed"
    logger.info("wifi: joined %r on %s — waiting for an address", ssid, iface)
    end = time.time() + 25
    while time.time() < end:
        if is_online(2.0):
            return "online"
        time.sleep(1)
    return "no_internet"


def connect(ssid: str, password: str = "") -> bool:
    """Dashboard API: True if she joined the network."""
    return join(ssid, password) in ("online", "no_internet")
