"""Compact exact ACL defaults for dashboards with many windows."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace

from .acl_explain import evaluate_window_access


def compact_matrix(windows, ctx, exceptions):
    """Group the same policy inputs, then adjust exact totals for explicit rules."""
    native = {}
    members = defaultdict(list)
    classes = {}
    order = {}
    window_class = {}
    for win in windows:
        scope, uid = key = (win["scope"], win["id"])
        policy = ctx.effective_policy(*key)
        signature = (
            scope,
            *ctx.effective_recall_enabled(*key),
            policy["read_mode"],
            policy["share_mode"],
            ctx.window_categories.get(key) == "bot_personal_archive"
            or uid.lower().startswith("bot_personal:"),
        )
        idx = order.setdefault(signature, len(order))
        window_class[key] = idx
        classes[f"{scope}:{uid}"] = idx
        members[idx].append(key)
        if not win.get("is_system"):
            native[key] = win
    actual = {i: [key for key in keys if key in native] for i, keys in members.items()}
    defaults = replace(ctx, rules=[], rule_index={})
    table = {}
    stats = Counter()
    directions = Counter()
    explicit_directions = Counter()
    outgoing = defaultdict(Counter)
    incoming = defaultdict(Counter)

    def count(verdict, n, a, b):
        stats["total_directed_pairs"] += n
        stats["effective_allowed_pairs"] += n * int(verdict.effective_allowed)
        kind = (
            "explicit_allow"
            if verdict.effective_state == "explicit_allow_redundant"
            else verdict.effective_state
        )
        stats[kind + "_pairs"] += n
        if verdict.effective_allowed:
            directions[(a, b)] += n
            if kind == "explicit_allow":
                explicit_directions[(a, b)] += n

    for i, owners in members.items():
        for j, readers in members.items():
            if i == j and len(owners) < 2:
                continue
            owner, reader = owners[0], readers[int(i == j)]
            verdict = evaluate_window_access(*owner, *reader, defaults)
            table[i, j] = verdict
            n = len(actual[i]) * (len(actual[j]) - int(i == j))
            count(verdict, n, owner[0], reader[0])
            if verdict.effective_allowed:
                for key in actual[i]:
                    outgoing[key][reader[0]] += len(actual[j]) - int(i == j)
                for key in actual[j]:
                    incoming[key][owner[0]] += len(actual[i]) - int(i == j)

    for (os, oid, rs, rid), specific in exceptions.items():
        owner, reader = (os, oid), (rs, rid)
        if owner not in native or reader not in native or owner == reader:
            continue
        baseline = table[window_class[owner], window_class[reader]]
        count(baseline, -1, os, rs)
        count(specific, 1, os, rs)
        change = int(specific.effective_allowed) - int(baseline.effective_allowed)
        outgoing[owner][rs] += change
        incoming[reader][os] += change

    group_keys = [k for k in native if k[0] == "group"]
    group_count = len(group_keys)
    private_count = len(native) - group_count
    strategy = {
        "groupCount": group_count,
        "privateCount": private_count,
        "g2gTotal": group_count * (group_count - 1),
        "g2gAllowed": directions["group", "group"],
        "g2gExplicitAllowed": explicit_directions["group", "group"],
        "g2pTotal": group_count * private_count,
        "g2pAllowed": directions["group", "private"],
        "p2gTotal": group_count * private_count,
        "p2gAllowed": directions["private", "group"],
        "p2pTotal": private_count * (private_count - 1),
        "p2pAllowed": directions["private", "private"],
        "isolatedGroups": [
            k[1]
            for k in group_keys
            if group_count > 1 and not (outgoing[k]["group"] or incoming[k]["group"])
        ],
        "blockedG2PGroups": [
            k[1] for k in group_keys if private_count and not outgoing[k]["private"]
        ],
        "allowedP2GGroups": [k[1] for k in group_keys if incoming[k]["private"]],
    }
    explicit_groups = {
        rule.get(side + "_id")
        for rule in ctx.rules
        for side in ("owner", "reader")
        if rule.get(side + "_scope") == "group"
    }
    warnings = []
    for key in group_keys:
        if key[1] in explicit_groups:
            continue
        i = window_class[key]
        names = []
        total = 0
        for j, targets in actual.items():
            if not targets or targets[0][0] != "group" or (i, j) not in table:
                continue
            if not any(
                table[pair].reason_code == "acl_blacklist_default"
                for pair in ((i, j), (j, i))
            ):
                continue
            total += len(targets) - int(i == j)
            for peer in targets[:7]:
                if peer != key and len(names) < 6:
                    names.append(native[peer].get("display_name") or peer[1])
        if total:
            name = native[key].get("display_name") or key[1]
            warnings.append(
                {
                    "scope": "group",
                    "id": key[1],
                    "display_name": name,
                    "implicit_peer_count": total,
                    "implicit_peers": names,
                    "has_zero_rules": True,
                    "priority": "high" if explicit_groups else "info",
                    "message_zh": f"「{name}」与 {total} 个群沿用默认窗口策略，实际引用仍会核对发言人。",
                }
            )
    compact = {}
    for (i, j), verdict in table.items():
        compact[f"{i}>{j}"] = {
            key: val
            for key, val in verdict.as_compact_dict().items()
            if key not in ("owner_id", "reader_id")
        }
    return {
        "real_pair_stats": dict(stats),
        "open_group_warnings": warnings,
        "route_defaults": {"classes": classes, "verdicts": compact},
        "strategy": strategy,
    }
