"""
kaldo
Anharmonic Lattice Dynamics
"""
import time
from hashlib import sha256
from itertools import takewhile, repeat
import numpy as np
from kaldo.helpers.logger import get_logger
logging = get_logger()

_DIGEST_BLOCK_BYTES = 1 << 26


def array_digest(*values):
    """Hash numeric shapes, dtypes and C-order values without copying a large strided array."""
    digest = sha256()
    for value in values:
        array = np.asarray(value)
        digest.update(str(array.shape).encode())
        digest.update(array.dtype.str.encode())
        if array.size == 0:
            continue
        if array.flags.c_contiguous:
            digest.update(memoryview(array).cast("B"))
        else:
            with np.nditer(array, flags=["external_loop", "buffered"], order="C",
                           buffersize=max(1, _DIGEST_BLOCK_BYTES // array.itemsize)) as blocks:
                for block in blocks:
                    digest.update(block.tobytes())
    return digest.hexdigest()[:16]


def timeit(method):
    def timed(*args, **kw):
        ts = time.time()
        result = method(*args, **kw)
        te = time.time()
        if 'log_time' in kw:
            name = kw.get('log_name', method.__name__.upper())
            kw['log_time'][name] = int((te - ts) * 1000)
        else:
            logging.info('%r  %2.2f s' % (method.__name__, (te - ts)))
        return result
    return timed


def count_rows(filename):
    f = open(filename, 'rb')
    bufgen = takewhile(lambda x: x, (f.raw.read(1024 * 1024) for _ in repeat(None)))
    return sum(buf.count(b'\n') for buf in bufgen if buf)





