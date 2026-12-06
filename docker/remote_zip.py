"""Seekable read-only file object over HTTP Range requests, so zipfile can
list / extract members of the (2.4 GB) public Autograsper sample dataset
without downloading the whole archive."""
import io
import urllib.request

DATASET_URL = ("https://cloudgripper.eecs.kth.se:8443/dataset/download/"
               "Autograsper_sample_dataset.zip")


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url, block=1 << 20):
        self.url, self.pos, self.block = url, 0, block
        req = urllib.request.Request(url, method="HEAD",
                                     headers={"User-Agent": "osrr-replication"})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
        self.bytes_fetched = 0
        self._cache_start, self._cache = -1, b""

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def _fetch(self, start, end):
        req = urllib.request.Request(self.url, headers={
            "Range": f"bytes={start}-{end - 1}", "User-Agent": "osrr-replication"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        self.bytes_fetched += len(data)
        return data

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        cs, c = self._cache_start, self._cache
        if not (cs <= self.pos and self.pos + n <= cs + len(c)):
            start = self.pos
            end = min(self.size, start + max(n, self.block))
            self._cache_start, self._cache = start, self._fetch(start, end)
            cs, c = self._cache_start, self._cache
        out = c[self.pos - cs:self.pos - cs + n]
        self.pos += len(out)
        return out

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)
