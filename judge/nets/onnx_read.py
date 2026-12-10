"""A minimal reader of ONNX files (protobuf wire format, no onnx package): the graph's nodes and initializers.
Enough for small CNN exports such as rembg's U^2-Net; reads only."""
import struct

import numpy as np

DTYPES = {1: np.float32, 6: np.int32, 7: np.int64, 10: np.float16, 11: np.float64}


def _varint(b, i):
    x = s = 0
    while True:
        c = b[i]
        i += 1
        x |= (c & 0x7f) << s
        s += 7
        if c < 0x80:
            return x, i


def fields(b):
    """(field number, wire type, value) of one message; value: int, or a memoryview for length-delimited"""
    i, n = 0, len(b)
    while i < n:
        key, i = _varint(b, i)
        f, w = key >> 3, key & 7
        if w == 0:
            v, i = _varint(b, i)
        elif w == 1:
            v, i = struct.unpack_from('<q', b, i)[0], i + 8
        elif w == 2:
            ln, i = _varint(b, i)
            v, i = b[i:i + ln], i + ln
        elif w == 5:
            v, i = struct.unpack_from('<i', b, i)[0], i + 4
        else:
            raise ValueError(f'wire type {w}')
        yield f, w, v


def _packed_varints(v):
    out, i = [], 0
    while i < len(v):
        x, i = _varint(v, i)
        out.append(x if x < 1 << 63 else x - (1 << 64))
    return out


def tensor(b):
    dims, dt, name, raw, fl, i64 = [], 1, '', None, [], []
    for f, w, v in fields(b):
        if f == 1:
            dims += _packed_varints(v) if w == 2 else [v]
        elif f == 2:
            dt = v
        elif f == 8:
            name = bytes(v).decode()
        elif f == 9:
            raw = bytes(v)
        elif f == 4:
            fl += list(np.frombuffer(bytes(v), np.float32)) if w == 2 else [struct.unpack('<f', struct.pack('<i', v))[0]]
        elif f == 7:
            i64 += _packed_varints(v) if w == 2 else [v]
    if raw is not None:
        a = np.frombuffer(raw, DTYPES[dt]).copy()
    elif fl:
        a = np.array(fl, np.float32)
    else:
        a = np.array(i64, np.int64)
    return name, a.reshape(dims) if dims else (a.reshape(()) if a.size == 1 else a)  # (no dims: a scalar)


def attribute(b):
    name, val, ints, floats = '', None, [], []
    for f, w, v in fields(b):
        if f == 1:
            name = bytes(v).decode()
        elif f == 2:
            val = struct.unpack('<f', struct.pack('<i', v))[0]
        elif f == 3:
            val = v if v < 1 << 63 else v - (1 << 64)
        elif f == 4:
            val = bytes(v).decode()
        elif f == 5:
            val = tensor(v)[1]
        elif f == 7:
            floats += list(np.frombuffer(bytes(v), np.float32)) if w == 2 else [struct.unpack('<f', struct.pack('<i', v))[0]]
        elif f == 8:
            ints += _packed_varints(v) if w == 2 else [v]
    return name, (ints if ints else floats if floats else val)


def node(b):
    n = {'input': [], 'output': [], 'op': '', 'name': '', 'attrs': {}}
    for f, w, v in fields(b):
        if f == 1:
            n['input'].append(bytes(v).decode())
        elif f == 2:
            n['output'].append(bytes(v).decode())
        elif f == 3:
            n['name'] = bytes(v).decode()
        elif f == 4:
            n['op'] = bytes(v).decode()
        elif f == 5:
            k, a = attribute(v)
            n['attrs'][k] = a
    return n


def value_info(b):
    name = ''
    for f, w, v in fields(b):
        if f == 1:
            name = bytes(v).decode()
    return name


def read(path):
    """-> {'nodes': [...], 'init': {name: array}, 'inputs': [...], 'outputs': [...]}"""
    data = memoryview(open(path, 'rb').read())
    graph = next(v for f, w, v in fields(data) if f == 7)
    g = {'nodes': [], 'init': {}, 'inputs': [], 'outputs': []}
    for f, w, v in fields(graph):
        if f == 1:
            g['nodes'].append(node(v))
        elif f == 5:
            k, a = tensor(v)
            g['init'][k] = a
        elif f == 11:
            g['inputs'].append(value_info(v))
        elif f == 12:
            g['outputs'].append(value_info(v))
    g['inputs'] = [x for x in g['inputs'] if x not in g['init']]
    return g
