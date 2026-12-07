"""Exercise the public fixture as an EP16 network of independent mailboxes."""
import random
import struct
from collections import Counter

import pytest

from port_zone_routes import build_metadata, partitions, reachable


@pytest.mark.parametrize("mode", ["reduce8", "pair-fold"])
@pytest.mark.parametrize("bs", [1, 32])
def test_all_mailboxes_and_final_outputs(mode, bs):
    # Exact rank quotas, eight distinct expert ranks, and independently scrambled
    # expanded-row order on every rank. Every expert produces a different value.
    rng = random.Random(19)
    patterns = [rng.sample(range(16), 8) for _ in range(bs)]
    routes = [[[(r + s) % 16 for r in pattern] for pattern in patterns] for s in range(16)]
    weights = [(i + 1) / 32 for i in range(8)]
    ids = [[] for _ in range(16)]
    for s, tokens in enumerate(routes):
        for t, selected in enumerate(tokens):
            for expert in selected:
                ids[expert].append((s, t, expert))
    for records in ids:
        rng.shuffle(records)
    # Distinct small integers make duplicate, missing and misweighted operands visible.
    def value(s, t, e):
        return s + 3 * t - 5 * e

    inbox, final, directories = {}, {}, []
    def put(box, key, v):
        assert key not in box
        box[key] = v

    for r in range(16):
        types, dests, directory, scales, masks = build_metadata(routes, 16, r, ids[r], mode, weights)
        directories.append((directory, scales, masks))
        for ident, kind, dest in zip(ids[r], types, dests):
            if kind == 1:
                assert reachable(r, dest[0])
                put(final, tuple(dest), value(*ident))
            elif kind == 3:
                _, relay, offset = dest
                assert reachable(r, relay)
                put(inbox, (relay, offset), value(*ident))
    for relay, (directory, _, _) in enumerate(directories):
        for record in directory:
            n, row, pos, anchor, s, t, first, _ = record[::2]
            operands = [inbox.pop((relay, (s * bs + t) * 8 + i)) for i in range(first, first + n)]
            if row != -1:
                assert ids[relay][row][:2] == (s, t)
                operands.insert(pos, value(*ids[relay][row]))
            coeffs = [struct.unpack("<f", struct.pack("<i", w))[0] for w in record[1::2]]
            assert reachable(relay, s)
            put(final, (s, t, anchor), sum(w * v for w, v in zip(coeffs, operands)))
    assert not inbox
    for s, (_, scales, masks) in enumerate(directories):
        for t, selected in enumerate(routes[s]):
            result = sum(scales[t][k] * final.pop((s, t, k)) for k in range(8) if masks[t] & (1 << k))
            assert result == sum(weights[k] * value(s, t, e) for k, e in enumerate(selected))
    assert not final


def test_physical_pairs_and_full_opposite_zone():
    zone = [0, 1, 4, 5, 8, 9, 12, 13]
    assert all(reachable(a, b) for a in zone for b in zone)
    assert reachable(6, 2) and reachable(2, 0) and not reachable(6, 0)
    opposite = [2, 3, 6, 7, 10, 11, 14, 15]
    assert list(partitions(0, opposite, "reduce8")) == [(2, list(range(8)))]
    ranks = [0, 1, 4, 5, 7, 9, 10, 14]
    folds = list(partitions(0, ranks, "pair-fold"))
    assert (4, [2, 3, 4]) in folds
    assert Counter(k for _, slots in folds for k in slots) == Counter(range(8))
    with pytest.raises(ValueError, match="distinct"):
        list(partitions(0, [2] * 8, "reduce8"))
