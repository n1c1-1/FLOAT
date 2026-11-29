"""The context menu of a block or a row: its items, each with whether the core accepts it now and why not.

An item is (text, action, args, enabled, why) or None (a separator). ``action`` is a core operation name (applied as
is), or a page action: "inspect" {block}, "rename" {row}, "mark_reviewed" {block}, "recompute" {block} (a block whose
result is of an earlier version of its method: the window plans it), "submenu" (args = its items).
Whether an operation is enabled is asked of the core by a dry run of it (nothing changes)."""
from __future__ import annotations

from ...graphcore.model import Index, out_ports
from ...graphcore.rules import off_reason
from ..i18n import _
from ..names import shown

FRAME_SOURCES = ("session", "calibration")


def _item(doc, text, op, args):
    """An item whose operation the core accepts, or greyed with its reason."""
    res = doc.try_many([(op, args)])
    return (text, op, args, res.ok, "" if res.ok else doc.say(res.reason))


def menu(doc, b):
    g = doc.graph
    ix = Index(g)
    if b in ix.row:                                     # a row (caption, card)
        return row_items(doc, ix, b)
    blk = g.blocks[b]
    k = blk.kind
    # Post's own block opens Post; a Combine layers block has its editor in Inspect, and its layer in Post besides
    items = [(_("Open Post") if k == "post" else _("Inspect"), "inspect", {"block": b}, True, "")]
    if k == "combine_layers":
        items.append((_("Open Post"), "open_post", {"block": b}, True, _("Post, with this block's layer selected")))
    if k != "post":
        text = _("Switch on (D)") if blk.off else _("Switch off (D)")
        why = off_reason(k)
        items.append((text, "switch_off", {"block": b}, False, doc.say(why)) if why else
                     _item(doc, text, "switch_off", {"block": b}))
        items.append(_item(doc, _("Remove pause") if blk.pause else _("Review pause"), "set_pause", {"block": b}))
        items.append((_("Mark reviewed"), "mark_reviewed", {"block": b}, doc.review(b) == "paused",
                      "" if doc.review(b) == "paused" else _("after a stop on this block")))
        if doc.state(b) == "done" and not blk.off and (doc.badges(b) or {}).get("earlier"):
            from ..graphnode import RECOMPUTE, RECOMPUTE_TIP          # its result is of an earlier version
            items.append((_(RECOMPUTE), "recompute", {"block": b}, True, _(RECOMPUTE_TIP)))
        if out_ports(blk):
            items.append(_item(doc, _("To Post"), "send_to_post", {"block": b}))
        else:
            items.append((_("To Post"), "send_to_post", {"block": b}, False, _("lights first")))
        if k == "stars":
            items += stars_items(doc, ix, b)
        if b in ix.row_of and k not in FRAME_SOURCES + ("combine", "combine_layers", "image"):
            items.append(_item(doc, _("Variant here"), "add_variant", {"block": b}))
    if k == "calibration":
        on = g.calibrate_together
        items.append(_item(doc, _("Calibrate separately") if on else _("Calibrate together"),
                           "set_calibrate_together", {"on": not on}))
    if b in ix.row_of:
        items.append(None)
        items += row_items(doc, ix, ix.row_of[b])
    if k != "post":
        items.append(None)
        items.append(_item(doc, _("Delete"), "remove_block", {"block": b}))
    return items


def stars_items(doc, ix, b):
    """The Stars/background block's two images (today's menu, graph.py): each to Post as it is, or out of it again;
    a Combine layers block putting the stars back on the starless image."""
    from ...graphcore.model import POST_PORT
    g = doc.graph
    out = []
    for port, on, off in (("Starless", _("Starless image to Post"), _("Starless image out of Post")),
                          ("Stars only", _("Stars to Post"), _("Stars out of Post"))):
        w = next((w for w in g.wires if w.src == [b, port] and w.dst[0] == ix.post), None)
        out.append(_item(doc, off, "unwire", {"wire": w.id}) if w is not None else
                   _item(doc, on, "wire", {"src": b, "src_port": port, "dst": ix.post, "dst_port": POST_PORT}))
    out.append(_item(doc, _("Combine layers"), "add_block", {"kind": "combine_layers",
                                                             "at": {"type": "comp", "after": b}}))
    return out


def align_items(doc, ix, rid):
    """The Align on choices of a stack: on another workflow (the engine's join_problem judges: a combination or a
    Combine layers is never a target, so it is not offered; a workflow that would make a loop is greyed with the
    client's words, as the old Align on block's list said it), its own grid, switched off; "reference for all" in one
    gesture."""
    from ...core.project2 import JOIN_NO_STACK
    g = doc.graph
    r = ix.row[rid]
    a = r.align or {}
    out = [_item(doc, _("Reference for all"), "set_reference", {"row": rid})]
    targets = []
    for x in g.rows:
        if x.id == rid or (x.blocks and x.blocks[0] in g.blocks and g.blocks[x.blocks[0]].kind == "combine_layers"):
            continue
        text = shown(x.name) if a.get("ref") != x.id else "✓ " + shown(x.name)
        args = {"row": rid, "ref": x.id}
        res = doc.try_many([("set_align", args)])
        if not res.ok and res.reason == JOIN_NO_STACK:
            continue                                  # never a target: not offered
        targets.append((text, "set_align", args, res.ok, "" if res.ok else doc.say(res.reason)))
    if targets:
        out.append(None)
    out += targets
    out.append(None)
    out.append(_item(doc, _("Own grid"), "own_grid", {"row": rid}))
    if r.align:
        out.append(_item(doc, _("Switch on") if a.get("off") else _("Switch off"), "set_align_off", {"row": rid}))
    out += method_items(doc, ix, rid)
    return out


#: why a method of Align on waits: no workflow to align on chosen yet
CHOOSE_TARGET_FIRST = "Choose the workflow to align on first"


def method_items(doc, ix, rid):
    """How the row is aligned on its target (the engine's Align on methods: stars, plate solutions), the one in use
    checked; plate solutions greyed for a stack, with the engine's reason (amendment A: Astrometry comes after it).
    Shown before a target is chosen too (greyed, with why): the methods are seen where they are chosen."""
    from ... import texts
    from ...core import workflow as wfl
    from ..i18n import language
    r = ix.row[rid]
    a = r.align or {}
    now = a.get("method") or wfl.DEFAULT_METHOD["align_on"]
    out = [None]
    for m in wfl.METHODS["align_on"]:
        text = texts.choice_label(m, language())
        text = ("✓ " + text) if m == now and a.get("ref") else text
        args = {"row": rid, "ref": a.get("ref"), "block": a.get("from"), "method": m}
        if not a.get("ref"):
            out.append((text, "set_align", args, False, _(CHOOSE_TARGET_FIRST)))
        elif m == "plate" and r.nights:
            from ...stages.align_on import NO_PLATE_STACK
            out.append((text, "set_align", args, False, texts.translate(NO_PLATE_STACK, language())))
        else:
            out.append(_item(doc, text, "set_align", args))
    return out


def _alignable(g, r) -> bool:
    """A row that can be aligned on another: a stack, or a workflow from an image (the core's set_align)."""
    return bool(r.nights) or any(g.blocks[b].kind in ("stacking", "image") for b in r.blocks if b in g.blocks)


def row_items(doc, ix, rid):
    r = ix.row[rid]
    items = []
    if r.nights:
        items.append(_item(doc, _("Add session"), "add_night", {"row": rid}))
    if _alignable(doc.graph, r):
        items.append((_("Align on"), "submenu", align_items(doc, ix, rid), True, ""))
    sub = [(_("Rename"), "rename", {"row": rid}, True, ""),
           _item(doc, _("Duplicate (Ctrl+D)"), "duplicate_row", {"row": rid}),
           _item(doc, _("Delete workflow"), "delete_row", {"row": rid})]
    items.append((_("Workflow “{name}”").format(name=shown(r.name)), "submenu", sub, True, ""))
    return items
