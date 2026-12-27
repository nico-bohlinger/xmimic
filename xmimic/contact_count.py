"""Says when NablaEngine had to drop contacts.

A world holds at most --nabla_max_contacts contacts and --nabla_max_rows constraint rows. The engine leaves out what is beyond them without
an error and only counts the control steps in which it happened. A training run prints this count at its end.
"""

import jax
import jax.numpy as jnp
import numpy as np

LIBRARY = {}  # of the loaded physics library: the name of its counters and its limits per world


def report() -> int:
    """Prints how many control steps of a world lost contacts or rows since the last report, over all cards, and returns the number."""
    if not LIBRARY:
        return 0
    from nablaengine.jax_ffi import DIAG

    call = jax.ffi.ffi_call(LIBRARY["counters"], jax.ShapeDtypeStruct((len(DIAG), 2), jnp.uint32), has_side_effect=True)
    total = np.zeros(len(DIAG), np.uint64)
    for card in jax.local_devices():
        with jax.default_device(card):
            words = np.asarray(jax.jit(lambda: call(reset=np.int32(1)))()).astype(np.uint64)
        total += words[:, 0] | (words[:, 1] << np.uint64(32))
    n = dict(zip(DIAG, total.tolist()))
    contacts, rows, steps = n["fwd_contact_overflow_worlds"], n["fwd_row_overflow_worlds"], n["fwd_worlds"]
    limits = f"at most {LIBRARY['contacts']} contacts and {LIBRARY['rows']} rows per world"
    if contacts or rows:
        print(f"WARNING [contacts] DROPPED in {contacts} (contacts) and {rows} (rows) of {steps} control steps of a world, {limits}: "
              "raise --nabla_max_contacts and --nabla_max_rows (4 rows per contact and 64)", flush=True)  # fmt: skip
    else:
        print(f"[contacts] none dropped in {steps} control steps of a world, {limits}", flush=True)
    return contacts + rows
