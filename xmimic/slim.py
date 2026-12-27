"""Stored programs without what running them does not need: XLA's PTX text, which it reads only if a program has no binary, and the
names and source lines of the instructions. That is half of the file. XLA builds a program again from its instructions when it loads
it, on one core, and is through with the training program after three quarters of the time. The kernels, the constants, the buffers and
the instructions themselves are copied byte for byte. Works on the wire format of XLA's messages (xla/service/hlo.proto and
xla/service/gpu: ExecutableAndOptionsProto, CompilationResultProto, HloModuleProtoWithConfig, HloModuleProto, HloComputationProto)."""


def _varint(b, i):
    value = shift = 0
    while True:
        byte = b[i]
        i += 1
        value |= (byte & 127) << shift
        shift += 7
        if byte < 128:
            return value, i


def _number(n):
    out = bytearray()
    while n > 127:
        out.append(n & 127 | 128)
        n >>= 7
    out.append(n)
    return bytes(out)


def _fields(b):
    """(number, start, end, content or None) of every field of a message; the content only of bytes, text and inner messages."""
    i = 0
    while i < len(b):
        start = i
        key, i = _varint(b, i)
        kind, content = key & 7, None
        if kind == 2:
            size, i = _varint(b, i)
            content, i = b[i : i + size], i + size
        elif kind == 0:
            i = _varint(b, i)[1]
        elif kind in (1, 5):
            i += 8 if kind == 1 else 4
        else:
            raise ValueError(f"not a message: wire type {kind}")
        if i > len(b):
            raise ValueError("a field ends behind its message")
        yield key >> 3, start, i, content


def _edit(b, path, last):
    """The message with ``last(content)`` in place of the messages at ``path`` (field numbers); None drops them."""
    out = []
    for number, start, end, content in _fields(b):
        if number != path[0] or content is None:
            out.append(b[start:end])
        elif (new := last(content) if len(path) == 1 else _edit(content, path[1:], last)) is not None:
            out += [_number(number << 3 | 2), _number(len(new)), new]
    return b"".join(out)


def slim(program):
    """``program``: the bytes of client.serialize_executable of a program for an NVIDIA card. The same program in fewer bytes."""
    result = {number: content for number, _, _, content in _fields(next(c for n, _, _, c in _fields(memoryview(program)) if n == 1))}
    text, binary = result.get(3), result.get(4)
    if not binary or not text or b".target sm_" not in bytes(text[:4096]):
        raise ValueError("no PTX text beside a binary where this version of XLA keeps them")
    return _edit(memoryview(_edit(memoryview(program), (1, 3), lambda _: None)), (1, 1, 1, 3, 2, 7), lambda _: None)
