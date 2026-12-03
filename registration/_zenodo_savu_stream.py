"""Private Layer-4 helper for HTTP 206 multi-range streaming of 32-bit Zenodo Savu HDF5 volumes.

Public Zenodo records (`12206815`, `13327651`, `13327682`, `13327692`, `13349402`) store
uncompressed `float32` Savu reconstructions (`4-TomopyRecon-tomo/data` or `4-AstraReconGpu-tomo/data`)
chunked as `(Nx, Cz, Ny)` in `(X, Z_vertical, Y)` layout. Because `compression=None` and CERN EOS
supports `HTTP 206` multi-range `Range:` headers (~250 byte ranges per keep-alive request), we can
stream exact strided or cropped 32-bit sub-volumes directly into local HDF5 caches (`dataset="volume"`,
canonical `(Z, Y, X)`) without downloading 270+ GB of full reconstructions or requiring SCARF/Hamilton.
"""

from __future__ import annotations

import hashlib
import http.client
import io
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np

_HDR_RE = re.compile(rb"Content-Range:\s*bytes\s+(\d+)-(\d+)/\d+\r?\n\r?\n")
_USER_AGENT = "zn13x-bench/2.0.1"


def parse_eos_multipart_byteranges(
    raw: bytes,
    expected_ranges: Sequence[Tuple[int, int]],
) -> List[bytes]:
    """Parse single-range or CERN EOS `multipart/byteranges` HTTP 206 payloads bit-exactly."""
    if len(expected_ranges) == 1:
        s, e = expected_ranges[0]
        expected_len = e - s + 1
        if len(raw) != expected_len:
            raise IOError(f"Single-range length mismatch: got {len(raw)} bytes, expected {expected_len}.")
        return [raw]

    parsed: Dict[Tuple[int, int], bytes] = {}
    pos = 0
    while True:
        m = _HDR_RE.search(raw, pos)
        if not m:
            break
        s, e = int(m.group(1)), int(m.group(2))
        nbytes = e - s + 1
        data_start = m.end()
        if data_start + nbytes > len(raw):
            raise IOError(f"Truncated multipart body for range {s}-{e}.")
        parsed[(s, e)] = raw[data_start : data_start + nbytes]
        pos = data_start + nbytes

    if len(parsed) != len(expected_ranges):
        raise IOError(f"Parsed {len(parsed)} byte ranges, expected {len(expected_ranges)}.")
    return [parsed[(int(s), int(e))] for s, e in expected_ranges]


class ZenodoKeepAliveClient:
    """Persistent HTTPS range client with rate-limit backoff for Zenodo/CERN EOS."""

    def __init__(self, url: str, min_interval_sec: float = 0.48) -> None:
        self.source_url = url
        self.min_interval_sec = float(min_interval_sec)
        self._last_req_ts = 0.0

        req = urllib.request.Request(url, headers={"Range": "bytes=0-15", "User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=45) as resp:
            self.resolved_url = resp.geturl()
            cr = resp.headers.get("Content-Range", "")
            if "/" not in cr:
                raise IOError(f"Server did not return Content-Range for {url}: status={resp.status}")
            self.size = int(cr.split("/")[-1])
            _ = resp.read()

        parsed = urllib.parse.urlsplit(self.resolved_url)
        self.host = parsed.netloc
        self.path = parsed.path + (("?" + parsed.query) if parsed.query else "")
        self._conn: Optional[http.client.HTTPSConnection] = None
        self._connect()

    def _connect(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
        self._conn = http.client.HTTPSConnection(self.host, timeout=90)

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def fetch_ranges(self, ranges: Sequence[Tuple[int, int]], throttle: bool = True) -> List[bytes]:
        if not ranges:
            return []
        rng_hdr = ", ".join(f"{int(s)}-{int(e)}" for s, e in ranges)
        if len(rng_hdr) > 7400:
            raise ValueError(f"Range header length {len(rng_hdr)} exceeds safe 7.4 KB nginx limit.")

        for attempt in range(6):
            if throttle and self.min_interval_sec > 0:
                elapsed = time.monotonic() - self._last_req_ts
                if elapsed < self.min_interval_sec:
                    time.sleep(self.min_interval_sec - elapsed)
            try:
                assert self._conn is not None
                self._conn.request(
                    "GET",
                    self.path,
                    headers={
                        "Range": f"bytes={rng_hdr}",
                        "User-Agent": _USER_AGENT,
                        "Connection": "keep-alive",
                    },
                )
                self._last_req_ts = time.monotonic()
                resp = self._conn.getresponse()
                raw = resp.read()
                if resp.status == 429:
                    retry_after = float(resp.getheader("Retry-After", "20"))
                    print(f"  [Zenodo 429] Rate limit reached; sleeping {retry_after + 1.0:.1f}s...", flush=True)
                    time.sleep(retry_after + 1.0)
                    self._connect()
                    continue
                if resp.status not in (200, 206):
                    raise IOError(f"Unexpected HTTP {resp.status} for {self.source_url}")
                return parse_eos_multipart_byteranges(raw, ranges)
            except Exception as exc:
                if attempt == 5:
                    raise
                time.sleep(1.5 * (attempt + 1))
                self._connect()
                _ = exc
        raise RuntimeError("Unreachable")


class _MetadataBlockIO(io.RawIOBase):
    """Cached 1 MiB block reader used strictly for reading HDF5 superblock and chunk B-trees."""

    def __init__(self, client: ZenodoKeepAliveClient, block_size: int = 1024 * 1024) -> None:
        self.client = client
        self.block_size = int(block_size)
        self.pos = 0
        self.cache: Dict[int, bytes] = {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = int(offset)
        elif whence == io.SEEK_CUR:
            self.pos += int(offset)
        elif whence == io.SEEK_END:
            self.pos = self.client.size + int(offset)
        return self.pos

    def tell(self) -> int:
        return self.pos

    def readinto(self, b: Any) -> int:
        if self.pos >= self.client.size:
            return 0
        n = min(len(b), self.client.size - self.pos)
        out = memoryview(b)
        written = 0
        while written < n:
            cur = self.pos + written
            bidx = cur // self.block_size
            if bidx not in self.cache:
                s = bidx * self.block_size
                e = min(self.client.size - 1, s + self.block_size - 1)
                self.cache[bidx] = self.client.fetch_ranges([(s, e)], throttle=False)[0]
            blk = self.cache[bidx]
            boff = cur % self.block_size
            take = min(n - written, len(blk) - boff)
            out[written : written + take] = blk[boff : boff + take]
            written += take
        self.pos += written
        return written


def stream_zenodo_savu_subvolume_to_h5(
    url: str,
    dataset_path: str,
    out_h5_path: Path | str,
    *,
    z_range: Tuple[int, Optional[int]] = (0, None),
    y_range: Tuple[int, Optional[int]] = (0, None),
    x_range: Tuple[int, Optional[int]] = (0, None),
    stride: int = 4,
    nominal_voxel_um: float = 1.0,
    max_ranges_per_request: int = 240,
    min_interval_sec: float = 0.54,
    num_workers: int = 5,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Stream a strided/cropped `(Z, Y, X)` `float32` sub-volume from a remote uncompressed Savu HDF5."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import threading

    out_p = Path(out_h5_path)
    if out_p.is_file() and not overwrite:
        with h5py.File(out_p, "r") as fh:
            if "volume" in fh and fh.attrs.get("stream_complete", False):
                shp = tuple(int(v) for v in fh["volume"].shape)
                return {
                    "out_h5": str(out_p),
                    "cached": True,
                    "shape_zyx": list(shp),
                    "effective_voxel_size_um": float(fh.attrs["effective_voxel_size_um"]),
                    "provenance": json.loads(str(fh.attrs["provenance_json"])),
                }

    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(".streaming.h5")
    t0 = time.time()
    meta_client = ZenodoKeepAliveClient(url, min_interval_sec=0.0)
    try:
        bio = _MetadataBlockIO(meta_client)
        with h5py.File(bio, "r") as rfh:
            ds = rfh[dataset_path]
            if ds.compression is not None:
                raise ValueError(f"Expected uncompressed Savu dataset at {dataset_path}, got {ds.compression}.")
            nx, nz, ny = (int(ds.shape[0]), int(ds.shape[1]), int(ds.shape[2]))
            cx, cz, cy = (int(ds.chunks[0]), int(ds.chunks[1]), int(ds.chunks[2]))
            if cx != nx or cy != ny:
                raise ValueError(f"Expected full-XY Savu chunks, got chunks={(cx, cz, cy)} for shape={(nx, nz, ny)}.")
            chunk_offsets: Dict[int, int] = {}
            for zc in range(0, nz, cz):
                chunk_offsets[zc] = int(ds.id.get_chunk_info_by_coord((0, zc, 0)).byte_offset)
    finally:
        meta_client.close()

    s = max(1, int(stride))
    z0 = max(0, int(z_range[0]))
    z1 = nz if z_range[1] is None else min(nz, int(z_range[1]))
    y0 = max(0, int(y_range[0]))
    y1 = ny if y_range[1] is None else min(ny, int(y_range[1]))
    x0 = max(0, int(x_range[0]))
    x1 = nx if x_range[1] is None else min(nx, int(x_range[1]))

    zs = list(range(z0, z1, s))
    ys = list(range(y0, y1, s))
    xs = list(range(x0, x1, s))
    y_span = (ys[-1] - y0) + 1
    y_nbytes = y_span * 4

    out_shape = (len(zs), len(ys), len(xs))
    eff_vox = float(nominal_voxel_um) * s

    tasks: List[Tuple[int, int, Tuple[int, int]]] = []
    for iz, z in enumerate(zs):
        zc = (z // cz) * cz
        zloc = z - zc
        base = chunk_offsets[zc]
        for ix, x in enumerate(xs):
            byte_s = base + ((x * cz + zloc) * ny + y0) * 4
            byte_e = byte_s + y_nbytes - 1
            tasks.append((iz, ix, (byte_s, byte_e)))

    batches: List[List[Tuple[int, int, Tuple[int, int]]]] = []
    cur_batch: List[Tuple[int, int, Tuple[int, int]]] = []
    cur_hdr_len = 0
    for item in tasks:
        seg_str = f"{item[2][0]}-{item[2][1]}"
        add_len = len(seg_str) + (2 if cur_batch else 0)
        if cur_batch and (len(cur_batch) >= max_ranges_per_request or cur_hdr_len + add_len > 7100):
            batches.append(cur_batch)
            cur_batch = []
            cur_hdr_len = 0
            add_len = len(seg_str)
        cur_batch.append(item)
        cur_hdr_len += add_len
    if cur_batch:
        batches.append(cur_batch)

    n_workers = max(1, min(int(num_workers), len(batches)))
    print(
        f"[Stream] {out_p.name}: target shape_zyx={out_shape} ({eff_vox:.4f} um/vox) "
        f"via {len(batches)} HTTP 206 batches ({n_workers} workers)...",
        flush=True,
    )

    rate_lock = threading.Lock()
    next_allowed = [0.0]
    tls_local = threading.local()
    created_clients: List[ZenodoKeepAliveClient] = []
    clients_lock = threading.Lock()

    def _get_worker_client() -> ZenodoKeepAliveClient:
        cli = getattr(tls_local, "client", None)
        if cli is None:
            cli = ZenodoKeepAliveClient(url, min_interval_sec=0.0)
            tls_local.client = cli
            with clients_lock:
                created_clients.append(cli)
        return cli

    def _fetch_batch(bi: int, batch: List[Tuple[int, int, Tuple[int, int]]]) -> Tuple[int, List[bytes]]:
        with rate_lock:
            now = time.monotonic()
            wait = next_allowed[0] - now
            next_allowed[0] = max(now, next_allowed[0]) + float(min_interval_sec)
        if wait > 0:
            time.sleep(wait)
        cli = _get_worker_client()
        parts = cli.fetch_ranges([b[2] for b in batch], throttle=False)
        return bi, parts

    vol = np.zeros(out_shape, dtype=np.float32)
    done_mask = np.zeros(len(batches), dtype=bool)
    if tmp_p.is_file() and not overwrite:
        try:
            with h5py.File(tmp_p, "r") as rtmp:
                if (
                    "volume" in rtmp
                    and "done_batches" in rtmp
                    and tuple(int(v) for v in rtmp["volume"].shape) == out_shape
                    and int(rtmp["done_batches"].shape[0]) == len(batches)
                ):
                    vol[:] = rtmp["volume"][:]
                    done_mask[:] = rtmp["done_batches"][:]
                    print(
                        f"  [Resume] {out_p.name}: resuming from {int(done_mask.sum())}/{len(batches)} cached batches",
                        flush=True,
                    )
        except Exception:
            done_mask[:] = False

    def _flush_checkpoint() -> None:
        with h5py.File(tmp_p, "w") as cfh:
            cfh.create_dataset("volume", data=vol, chunks=True)
            cfh.create_dataset("done_batches", data=done_mask)

    pending_indices = [bi for bi in range(len(batches)) if not done_mask[bi]]
    completed = int(done_mask.sum())
    newly_done = 0
    try:
        if pending_indices:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                futs = [pool.submit(_fetch_batch, bi, batches[bi]) for bi in pending_indices]
                for fut in as_completed(futs):
                    bi, parts = fut.result()
                    batch = batches[bi]
                    for (iz, ix, _), raw_part in zip(batch, parts):
                        vol[iz, :, ix] = np.frombuffer(raw_part, dtype="<f4")[::s]
                    done_mask[bi] = True
                    completed += 1
                    newly_done += 1
                    if newly_done % 100 == 0:
                        _flush_checkpoint()
                    if completed % 60 == 0 or completed == len(batches):
                        dt = time.time() - t0
                        pct = 100.0 * completed / max(1, len(batches))
                        print(f"  [{out_p.name}] {completed}/{len(batches)} ({pct:.1f}%) elapsed={dt:.1f}s", flush=True)
    finally:
        for cli in created_clients:
            cli.close()
        if not np.all(done_mask) and newly_done > 0:
            _flush_checkpoint()

    prov = {
        "zenodo_url": url,
        "source_dataset": dataset_path,
        "full_shape_zyx": [nz, ny, nx],
        "z_range": [z0, z1],
        "y_range": [y0, y1],
        "x_range": [x0, x1],
        "stride": s,
        "nominal_voxel_um": float(nominal_voxel_um),
        "effective_voxel_size_um": eff_vox,
        "http_batches": len(batches),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    with h5py.File(tmp_p, "w") as out_fh:
        out_fh.create_dataset("volume", data=vol, chunks=True)
        out_fh.attrs["stream_complete"] = True
        out_fh.attrs["effective_voxel_size_um"] = eff_vox
        out_fh.attrs["provenance_json"] = json.dumps(prov)
    tmp_p.replace(out_p)

    return {
        "out_h5": str(out_p),
        "cached": False,
        "shape_zyx": list(out_shape),
        "effective_voxel_size_um": eff_vox,
        "provenance": prov,
    }


def download_zenodo_file(
    url: str,
    dest_path: Path | str,
    expected_md5: Optional[str] = None,
) -> Path:
    """Download a full file (e.g. DIAD `.nxs` sinogram) with atomic rename and optional MD5 verification."""
    dest = Path(dest_path)
    if dest.is_file() and dest.stat().st_size > 0:
        if expected_md5 is None:
            return dest
        h = hashlib.md5()
        with open(dest, "rb") as fh:
            for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
                h.update(chunk)
        if h.hexdigest().lower() == expected_md5.lower():
            return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    h = hashlib.md5()
    t0 = time.time()
    total = 0
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out_fh:
        while True:
            buf = resp.read(4 * 1024 * 1024)
            if not buf:
                break
            out_fh.write(buf)
            h.update(buf)
            total += len(buf)
    if expected_md5 is not None and h.hexdigest().lower() != expected_md5.lower():
        tmp.unlink(missing_ok=True)
        raise IOError(f"MD5 mismatch on {dest.name}: got {h.hexdigest()}, expected {expected_md5}")
    tmp.replace(dest)
    print(f"[Download] {dest.name}: {total / 1e6:.1f} MB in {time.time() - t0:.1f}s", flush=True)
    return dest
