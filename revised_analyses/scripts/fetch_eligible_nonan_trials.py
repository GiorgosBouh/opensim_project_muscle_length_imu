#!/usr/bin/env python3
"""Fetch only the six quality-eligible NONAN trials for each added participant.

Uses HTTP byte ranges against the public Figshare ZIP archives. It does not
download complete participant archives. Every extracted member is checked
against the ZIP central-directory size and CRC-32 before being retained.
"""
from __future__ import annotations

import concurrent.futures
import csv
import json
import os
import re
import struct
import threading
import urllib.request
import zlib
from pathlib import Path

ROOT = Path(os.environ.get('NONAN_DATA_ROOT', 'data/nonan')).resolve()
META_DIR = Path(os.environ.get('NONAN_METADATA_ROOT', 'external_validation_data/nonan_figshare_27815034')).resolve()
TRIAL_CSV = META_DIR / 'subject_trial_characteristics/Gaitprint_trial_characteristics.csv'
ARTICLE_JSON = META_DIR / 'figshare_article_27815034.json'
OUT_CSV = Path(__file__).resolve().parents[1] / 'outputs/nonan/nonan_selective_download_manifest.csv'
FLAGS = ['healthy', 'full_trial', 'contacts', 'lower_body']
DAYS = ['D01', 'D02']
TRIALS = ['T01', 'T02', 'T03']
WORKERS = 3


def byte_range(url: str, start: int, end: int, total: int) -> bytes:
    request = urllib.request.Request(url, headers={'Range': f'bytes={start}-{end}'})
    with urllib.request.urlopen(request, timeout=180) as response:
        if response.status != 206:
            raise RuntimeError(f'Range request returned HTTP {response.status}')
        expected = f'bytes {start}-{end}/{total}'
        actual = response.headers.get('Content-Range', '')
        if actual != expected:
            raise RuntimeError(f'Unexpected Content-Range {actual!r}; expected {expected!r}')
        data = response.read()
    if len(data) != end - start + 1:
        raise RuntimeError(f'Range length mismatch: {len(data)} bytes')
    return data


def zip_directory(url: str, total: int) -> dict[str, dict[str, int]]:
    tail_size = min(total, 65557)
    tail_start = total - tail_size
    tail = byte_range(url, tail_start, total - 1, total)
    eocd_pos = tail.rfind(b'PK\x05\x06')
    if eocd_pos < 0 or len(tail) - eocd_pos < 22:
        raise RuntimeError('ZIP end-of-central-directory record not found')
    vals = struct.unpack_from('<4s4H2LH', tail, eocd_pos)
    _, _, _, _, n_entries, cd_size, cd_offset, _ = vals
    if n_entries == 0xffff or cd_size == 0xffffffff or cd_offset == 0xffffffff:
        eocd_global = tail_start + eocd_pos
        locator = byte_range(url, eocd_global - 20, eocd_global - 1, total)
        sig, _, zip64_offset, _ = struct.unpack('<4sLQL', locator)
        if sig != b'PK\x06\x07':
            raise RuntimeError('ZIP64 locator is missing')
        z64 = byte_range(url, zip64_offset, zip64_offset + 55, total)
        record = struct.unpack('<4sQ2H2L4Q', z64)
        if record[0] != b'PK\x06\x06':
            raise RuntimeError('ZIP64 end record is invalid')
        n_entries, cd_size, cd_offset = record[7], record[8], record[9]
    cd = byte_range(url, cd_offset, cd_offset + cd_size - 1, total)
    members: dict[str, dict[str, int]] = {}
    pos = 0
    while pos + 46 <= len(cd) and cd[pos:pos + 4] == b'PK\x01\x02':
        fields = struct.unpack_from('<4s6H3I5H2I', cd, pos)
        flags, method, crc, csize, usize = fields[3], fields[4], fields[7], fields[8], fields[9]
        nlen, elen, clen, local_offset = fields[10], fields[11], fields[12], fields[16]
        name_bytes = cd[pos + 46:pos + 46 + nlen]
        name = name_bytes.decode('utf-8' if flags & 0x800 else 'cp437')
        extra = cd[pos + 46 + nlen:pos + 46 + nlen + elen]
        if csize == 0xffffffff or usize == 0xffffffff or local_offset == 0xffffffff:
            i = 0
            while i + 4 <= len(extra):
                tag, length = struct.unpack_from('<HH', extra, i)
                payload = extra[i + 4:i + 4 + length]
                if tag == 0x0001:
                    q = 0
                    if usize == 0xffffffff:
                        usize = struct.unpack_from('<Q', payload, q)[0]; q += 8
                    if csize == 0xffffffff:
                        csize = struct.unpack_from('<Q', payload, q)[0]; q += 8
                    if local_offset == 0xffffffff:
                        local_offset = struct.unpack_from('<Q', payload, q)[0]
                    break
                i += 4 + length
        members[name] = {'method': method, 'crc': crc, 'compressed_size': csize,
                         'size': usize, 'local_offset': local_offset}
        pos += 46 + nlen + elen + clen
    if len(members) != n_entries:
        raise RuntimeError(f'Central-directory entry count mismatch ({len(members)} != {n_entries})')
    return members


def local_data_offset(url: str, total: int, info: dict[str, int]) -> int:
    off = info['local_offset']
    header = byte_range(url, off, off + 29, total)
    fields = struct.unpack('<4s5H3I2H', header)
    if fields[0] != b'PK\x03\x04':
        raise RuntimeError('Invalid ZIP local file header')
    return off + 30 + fields[9] + fields[10]


def extract_member(url: str, archive_size: int, member: str, info: dict[str, int], dest: Path) -> None:
    if info['method'] not in (0, 8):
        raise RuntimeError(f'Unsupported ZIP compression method {info["method"]}: {member}')
    data_start = local_data_offset(url, archive_size, info)
    csize = info['compressed_size']
    request = urllib.request.Request(url, headers={'Range': f'bytes={data_start}-{data_start+csize-1}'})
    temp = dest.with_suffix(dest.suffix + '.partial')
    dest.parent.mkdir(parents=True, exist_ok=True)
    crc = 0
    usize = 0
    decomp = zlib.decompressobj(-15) if info['method'] == 8 else None
    try:
        with urllib.request.urlopen(request, timeout=300) as response, temp.open('wb') as out:
            if response.status != 206:
                raise RuntimeError(f'Member range request returned HTTP {response.status}')
            expected = f'bytes {data_start}-{data_start+csize-1}/{archive_size}'
            actual = response.headers.get('Content-Range', '')
            if actual != expected:
                raise RuntimeError(f'Unexpected member Content-Range {actual!r}; expected {expected!r}')
            remaining = csize
            while remaining:
                block = response.read(min(2 * 1024 * 1024, remaining))
                if not block:
                    raise RuntimeError(f'Truncated ZIP member: {member}')
                remaining -= len(block)
                raw = block if decomp is None else decomp.decompress(block)
                if raw:
                    out.write(raw); crc = zlib.crc32(raw, crc); usize += len(raw)
            if decomp is not None:
                raw = decomp.flush()
                if raw:
                    out.write(raw); crc = zlib.crc32(raw, crc); usize += len(raw)
        if usize != info['size'] or crc & 0xffffffff != info['crc']:
            raise RuntimeError(f'CRC/size verification failed for {member}: size {usize}/{info["size"]}, CRC {crc & 0xffffffff:08x}/{info["crc"]:08x}')
        temp.replace(dest)
    except Exception:
        temp.unlink(missing_ok=True)
        dest.unlink(missing_ok=True)
        raise


def main() -> None:
    import pandas as pd

    trials = pd.read_csv(TRIAL_CSV)
    target = trials[(trials.group == 'G03') & (trials.block == 'B01') &
                    trials.trial.isin(TRIALS)].copy()
    target['pass'] = target[FLAGS].eq(1).all(axis=1)
    eligible = []
    for sid, group in target.groupby('id'):
        if len(group) == 6 and set(group.day) == set(DAYS) and bool(group['pass'].all()):
            eligible.append(sid)
    local = {p.stem for p in ROOT.glob('S*.zip')} | {
        p.name for p in ROOT.glob('S[0-9][0-9][0-9]') if p.is_dir()}
    added = sorted(set(eligible) - local)
    if len(eligible) != 29 or len(added) != 19:
        raise RuntimeError(f'Eligibility changed: {len(eligible)} eligible, {len(added)} absent')
    files = json.loads(ARTICLE_JSON.read_text())['files']
    archives = {f['name'][:-4]: f for f in files
                if f['name'].startswith('S') and f['name'].endswith('.zip')}
    print(f'Eligible {len(eligible)}; already local {len(eligible)-len(added)}; fetching {len(added)}', flush=True)

    directories = {}
    for sid in added:
        archive = archives[sid]
        print(f'Reading ZIP directory {sid}', flush=True)
        directories[sid] = zip_directory(archive['download_url'], archive['size'])

    jobs = []
    for sid in added:
        archive = archives[sid]
        for day in DAYS:
            for trial in TRIALS:
                name = f'{sid}/{sid}_G03_{day}_B01_{trial}.csv'
                info = directories[sid].get(name)
                if info is None:
                    raise RuntimeError(f'Missing member {name} from Figshare archive')
                dest = ROOT / sid / f'{sid}_G03_{day}_B01_{trial}.csv'
                jobs.append((sid, archive, name, info, dest))

    rows = []
    lock = threading.Lock()
    def run(job):
        sid, archive, member, info, dest = job
        extract_member(archive['download_url'], archive['size'], member, info, dest)
        result = {'subject': sid, 'member': member, 'archive_bytes': archive['size'],
                  'member_compressed_bytes': info['compressed_size'], 'member_bytes': info['size'],
                  'crc32': f'{info["crc"]:08x}', 'status': 'CRC verified', 'path': str(dest)}
        with lock:
            rows.append(result)
            print(f'CRC verified {len(rows)}/{len(jobs)}: {member}', flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(run, job) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    with OUT_CSV.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(sorted(rows, key=lambda r: (r['subject'], r['member'])))
    print(f'Completed {len(rows)} verified trial files; manifest: {OUT_CSV}', flush=True)


if __name__ == '__main__':
    main()
