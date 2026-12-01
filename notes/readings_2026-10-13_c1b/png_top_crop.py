"""Keep the top N rows of a non-interlaced 8-bit PNG (filtered scanlines only refer to the row above)."""
import struct, sys, zlib
src, dst, keep = sys.argv[1], sys.argv[2], int(sys.argv[3])
data = open(src, "rb").read()
assert data[:8] == b"\x89PNG\r\n\x1a\n"
pos, chunks = 8, []
while pos < len(data):
    n = struct.unpack(">I", data[pos:pos + 4])[0]
    typ = data[pos + 4:pos + 8]
    chunks.append((typ, data[pos + 8:pos + 8 + n]))
    pos += 12 + n
ihdr = chunks[0][1]
w, h, depth, ctype, comp, filt, inter = struct.unpack(">IIBBBBB", ihdr)
assert depth == 8 and inter == 0, (depth, inter)
bpp = {0: 1, 2: 3, 4: 2, 6: 4}[ctype]
raw = zlib.decompress(b"".join(c for t, c in chunks if t == b"IDAT"))
stride = 1 + w * bpp
assert len(raw) == stride * h
new = zlib.compress(raw[:stride * keep], 9)
def chunk(t, c):
    return struct.pack(">I", len(c)) + t + c + struct.pack(">I", zlib.crc32(t + c) & 0xffffffff)
out = [b"\x89PNG\r\n\x1a\n", chunk(b"IHDR", struct.pack(">IIBBBBB", w, keep, depth, ctype, comp, filt, inter))]
done = False
for t, c in chunks[1:]:
    if t == b"IDAT":
        if not done:
            out.append(chunk(b"IDAT", new)); done = True
    else:
        out.append(chunk(t, c))
open(dst, "wb").write(b"".join(out))
print("kept %d of %d rows, %dx%d, colour type %d" % (keep, h, w, keep, ctype))
