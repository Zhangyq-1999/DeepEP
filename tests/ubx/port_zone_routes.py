"""EP16 review fixture. Build relay metadata on the host before entering Combine."""

import struct


def reachable(a, b):
    return 0 <= a < 16 and 0 <= b < 16 and (a // 4 == b // 4 or (a ^ b) & 2 == 0)


def partitions(source, ranks, mode):
    """Yield a relay (None means direct) and its ordered TopK slots."""
    if mode not in ("reduce8", "pair-fold") or len(ranks) != 8 or len(set(ranks)) != 8:
        raise ValueError("Port zones require eight distinct expert ranks per token")
    if not 0 <= source < 16 or any(not 0 <= rank < 16 for rank in ranks):
        raise ValueError("Invalid EP16 rank")
    fold_groups = set()
    if mode == "pair-fold":
        hits = set(ranks)
        fold_groups = {r // 4 for r in hits if r // 4 != source // 4
                       and (r ^ source) & 2 == 0 and (r ^ 1) in hits}
    buckets = {}
    for slot, rank in enumerate(ranks):
        if rank // 4 in fold_groups:
            relay = rank // 4 * 4 + source % 4
        elif (rank ^ source) & 2:
            relay = source ^ 2
        else:
            yield None, [slot]
            continue
        buckets.setdefault(relay, []).append(slot)
    for relay, slots in buckets.items():
        if len(slots) == 1 and reachable(ranks[slots[0]], source):
            yield None, slots
        else:
            yield relay, slots


def coefficient_word(weight):
    return struct.unpack("<i", struct.pack("<f", weight))[0]


def build_metadata(routes, experts, rank, identities, mode, slot_weights):
    """Identities follow actual expanded row order. A relay can have zero local operands."""
    bs = len(routes[rank])
    if len(routes) != 16 or experts % 16 or len(slot_weights) != 8:
        raise ValueError("Expected EP16 and K8")
    local = experts // 16
    rows = {key: index for index, key in enumerate(identities)}
    if len(rows) != len(identities) or len(rows) != bs * 8:
        raise ValueError("Expected the balanced normal fixture")
    types, destinations = [0] * len(rows), [[0, 0, 0] for _ in rows]
    directory = []
    masks, weights = [0] * bs, [[0.] * 8 for _ in range(bs)]
    for token in range(bs):
        for source in range(16):
            selected = routes[source][token]
            ranks = [expert // local for expert in selected]
            next_slot = {}
            for relay, slots in partitions(source, ranks, mode):
                anchor = slots[0]
                destination = [source, token, anchor]
                if source == rank:
                    masks[token] |= 1 << anchor
                    weights[token][anchor] = slot_weights[anchor] if len(slots) == 1 else 1.
                if relay is None:
                    if ranks[anchor] == rank:
                        row = rows[source, token, selected[anchor]]
                        types[row], destinations[row] = 1, destination
                    continue
                local_pos = next((j for j, slot in enumerate(slots) if ranks[slot] == relay), -1)
                count = len(slots) - int(local_pos >= 0)
                first = next_slot.get(relay, 1)
                if count < 1 or first + count > 8 or not reachable(relay, source):
                    raise ValueError("Unrepresentable relay task")
                next_slot[relay] = first + count
                if relay == rank:
                    local_row = rows[source, token, selected[slots[local_pos]]] if local_pos >= 0 else -1
                    record = [0] * 16
                    record[::2] = [count, local_row, local_pos, anchor, source, token, first, 0]
                    for j, slot in enumerate(slots):
                        record[2 * j + 1] = coefficient_word(slot_weights[slot] if len(slots) > 1 else 1.)
                    directory.append(record)
                for j, slot in enumerate(slots):
                    if not reachable(ranks[slot], relay):
                        raise ValueError("Cross-zone Clos hop")
                    if ranks[slot] == rank:
                        row = rows[source, token, selected[slot]]
                        if j == local_pos:
                            types[row], destinations[row] = 2, destination
                        else:
                            ordinal = first + j - int(0 <= local_pos < j)
                            types[row] = 3
                            destinations[row] = [0, relay, (source * bs + token) * 8 + ordinal]
    if len(directory) > 6 * bs or not all(types):
        raise ValueError("Invalid directory size or uncovered expert row")
    return types, destinations, directory, weights, masks


def install(handle, received, entries, routes, experts, rank, mode, slot_weights):
    import torch

    count = sum(map(len, entries))
    encoded = received[:count, :4].int().cpu().tolist()
    identities = []
    for index, expert_rows in enumerate(entries):
        expert = rank * len(entries) + index
        start = len(identities)
        for hi_s, lo_s, hi_t, lo_t in encoded[start:start + len(expert_rows)]:
            identities.append((16 * hi_s + lo_s, 16 * hi_t + lo_t, expert))
    types, destinations, directory, weights, masks = build_metadata(
        routes, experts, rank, identities, mode, slot_weights)
    for name, values in (("token_type", types), ("destination_index", destinations),
                         ("source_weights", weights), ("source_mask", masks)):
        tensor = getattr(handle, name).clone()
        tensor[:len(values)].copy_(torch.tensor(values, dtype=tensor.dtype, device=tensor.device))
        setattr(handle, name, tensor)
    bs = len(routes[rank])
    tensor = torch.zeros((1 + 6 * bs, 16), dtype=torch.int32)
    tensor[0, 0] = len(directory)
    if directory:
        tensor[1:1 + len(directory)] = torch.tensor(directory, dtype=torch.int32)
    handle._ubx_port_zone_directory = tensor.reshape(-1, 8, 2).to(handle.token_type.device)
