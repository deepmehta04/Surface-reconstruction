/**
 * Minimal TIFF reader for the upload page.
 *
 * Browsers other than Safari cannot show TIFF files in an <img>, so a TIFF stereo pair (the usual output of
 * scientific camera systems such as VIC-3D) could never be previewed and, before this module existed, was
 * silently ignored by the upload form. This reads the image size from the file header (any TIFF) and decodes
 * a small preview for the common uncompressed 8/16-bit grey or RGB layouts. Anything else still gets its size,
 * and the server (OpenCV) does the real decoding.
 */

export interface TiffInfo {
  width: number;
  height: number;
  bitsPerSample: number;
  samplesPerPixel: number;
  compression: number;
  photometric: number;
}

interface Ifd {
  info: TiffInfo;
  stripOffsets: number[];
  stripByteCounts: number[];
  rowsPerStrip: number;
  planar: number;
  tiled: boolean;
  littleEndian: boolean;
}

const TYPE_SIZE: Record<number, number> = { 1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 16: 8 };

function readIfd(buffer: ArrayBuffer): Ifd | null {
  if (buffer.byteLength < 16) return null;
  const dv = new DataView(buffer);
  const order = dv.getUint16(0, false);
  const little = order === 0x4949;
  if (!little && order !== 0x4d4d) return null;
  if (dv.getUint16(2, little) !== 42) return null; // classic TIFF only (not BigTIFF)
  const ifdOffset = dv.getUint32(4, little);
  if (ifdOffset + 2 > buffer.byteLength) return null;
  const count = dv.getUint16(ifdOffset, little);

  const values = (entryPos: number): number[] => {
    const type = dv.getUint16(entryPos + 2, little);
    const n = dv.getUint32(entryPos + 4, little);
    const size = (TYPE_SIZE[type] ?? 1) * n;
    const dataPos = size <= 4 ? entryPos + 8 : dv.getUint32(entryPos + 8, little);
    if (dataPos + size > buffer.byteLength || n > 1_000_000) return [];
    const out: number[] = [];
    for (let i = 0; i < n; i++) {
      if (type === 3) out.push(dv.getUint16(dataPos + i * 2, little));
      else if (type === 4) out.push(dv.getUint32(dataPos + i * 4, little));
      else if (type === 1 || type === 7) out.push(dv.getUint8(dataPos + i));
      else return [];
    }
    return out;
  };

  const tags = new Map<number, number[]>();
  for (let i = 0; i < count; i++) {
    const pos = ifdOffset + 2 + i * 12;
    if (pos + 12 > buffer.byteLength) break;
    tags.set(dv.getUint16(pos, little), values(pos));
  }
  const first = (tag: number, fallback: number) => tags.get(tag)?.[0] ?? fallback;
  const width = first(256, 0);
  const height = first(257, 0);
  if (!width || !height) return null;
  return {
    info: {
      width,
      height,
      bitsPerSample: first(258, 1),
      samplesPerPixel: first(277, 1),
      compression: first(259, 1),
      photometric: first(262, 1),
    },
    stripOffsets: tags.get(273) ?? [],
    stripByteCounts: tags.get(279) ?? [],
    rowsPerStrip: first(278, height),
    planar: first(284, 1),
    tiled: tags.has(322),
    littleEndian: little,
  };
}

/** Image size and layout from the TIFF header, or null if the file is not a readable classic TIFF. */
export function readTiffInfo(buffer: ArrayBuffer): TiffInfo | null {
  try {
    return readIfd(buffer)?.info ?? null;
  } catch {
    return null;
  }
}

export interface TiffPreview {
  width: number;       // preview size
  height: number;
  rgba: Uint8ClampedArray;
}

/**
 * Decodes a reduced-size RGBA preview. Supports uncompressed, striped, chunky 8 or 16 bit grey / RGB(A) images.
 * Returns null for everything else (the caller then shows a placeholder).
 */
export function decodeTiffPreview(buffer: ArrayBuffer, maxSide = 900): TiffPreview | null {
  try {
    const ifd = readIfd(buffer);
    if (!ifd) return null;
    const { info } = ifd;
    const bytes = info.bitsPerSample / 8;
    if (info.compression !== 1 || ifd.tiled || ifd.planar !== 1) return null;
    if (bytes !== 1 && bytes !== 2) return null;
    if (![1, 3, 4].includes(info.samplesPerPixel)) return null;
    if (ifd.stripOffsets.length === 0 || ifd.stripOffsets.length !== ifd.stripByteCounts.length) return null;

    const dv = new DataView(buffer);
    const spp = info.samplesPerPixel;
    const rowBytes = info.width * spp * bytes;
    const step = Math.max(1, Math.ceil(Math.max(info.width, info.height) / maxSide));
    const outW = Math.floor(info.width / step);
    const outH = Math.floor(info.height / step);
    const rgba = new Uint8ClampedArray(outW * outH * 4);
    const invert = info.photometric === 0 && spp === 1;

    const sample = (rowStart: number, x: number, channel: number): number => {
      const pos = rowStart + (x * spp + channel) * bytes;
      if (bytes === 1) return dv.getUint8(pos);
      return dv.getUint16(pos, ifd.littleEndian) >> 8;
    };

    for (let oy = 0; oy < outH; oy++) {
      const y = oy * step;
      const strip = Math.floor(y / ifd.rowsPerStrip);
      const rowInStrip = y - strip * ifd.rowsPerStrip;
      const rowStart = ifd.stripOffsets[strip] + rowInStrip * rowBytes;
      if (rowStart + rowBytes > buffer.byteLength) return null;
      for (let ox = 0; ox < outW; ox++) {
        const x = ox * step;
        let r: number, g: number, b: number;
        if (spp === 1) {
          r = g = b = sample(rowStart, x, 0);
          if (invert) r = g = b = 255 - r;
        } else {
          r = sample(rowStart, x, 0);
          g = sample(rowStart, x, 1);
          b = sample(rowStart, x, 2);
        }
        const o = (oy * outW + ox) * 4;
        rgba[o] = r; rgba[o + 1] = g; rgba[o + 2] = b; rgba[o + 3] = 255;
      }
    }
    return { width: outW, height: outH, rgba };
  } catch {
    return null;
  }
}
