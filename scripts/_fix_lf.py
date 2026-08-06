"""Convert CRLF to LF in-place (Windows-written scripts run under WSL)."""
import sys
from pathlib import Path

for arg in sys.argv[1:]:
    p = Path(arg)
    p.write_bytes(p.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n"))
    print("LF:", p)
