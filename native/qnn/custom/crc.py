"""Supply the load-segment CRC required by the board's unsigned PD loader."""

from pathlib import Path
import struct
import sys
import zlib


def add_crc(data):
    if data[:7] != b"\x7fELF\1\1\1":
        raise ValueError("Expected little-endian ELF32")
    kind, machine, _, _, ph, sh, _, _, ps, pn, ss, sn, _ = struct.unpack_from("<HH5I6H", data, 16)
    if (kind, machine, ps, ss) != (3, 164, 32, 40) or not 0 < sn < 65534 or sh + ss * sn > len(data):
        raise ValueError("Expected a linked Hexagon shared object")
    tag = 0xD3574956
    if any(struct.unpack_from("<I", data, sh + i * ss + 4)[0] == tag for i in range(sn)):
        raise ValueError("CRC section already present")
    # Move the section table first. The ELF header is part of the CRC.
    data.extend(bytes(-len(data) % 4))
    start = len(data)
    pos = start + (sn + 1) * ss
    data.extend(data[sh : sh + ss * sn])
    data.extend(struct.pack("<10I", 0, tag, 0, 0, pos, 16, 0, 0, 0, 0))
    struct.pack_into("<I", data, 32, start)
    struct.pack_into("<H", data, 48, sn + 1)
    crc = 0
    for i in range(pn):
        ty, off, _, _, filesz, memsz, _, _ = struct.unpack_from("<8I", data, ph + ps * i)
        if ty == 1:
            if not filesz <= memsz <= 64 * 1024**2 or off + filesz > start:
                raise ValueError("Invalid load segment")
            crc = zlib.crc32(data[off : off + filesz], crc)
            crc = zlib.crc32(bytes(memsz - filesz), crc)
    data.extend(struct.pack("<4sIII", b"SWIV", crc, 0, 0))
    return data


if __name__ == "__main__":
    for filename in sys.argv[1:]:
        path = Path(filename)
        path.write_bytes(add_crc(bytearray(path.read_bytes())))
