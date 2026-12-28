# SPDX-License-Identifier: GPL-3.0-or-later
import traceback

import bpy

from . import live, props, surface


def is_curve(o):
    return o.type == "CURVE" and type(o.data) is bpy.types.Curve


def is_surface(o):
    return o is not None and o.type == "MESH" and len(o.quadloft_lite.sources) > 0


def _finish(op, context, obj):
    """Select the surface and report what was built."""
    for o in context.selected_objects:
        o.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj
    for warning in obj.quadloft_lite.warnings.splitlines():
        op.report({"WARNING"}, warning)
    op.report({"INFO"}, obj.quadloft_lite.status)


class Base:
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        if not is_surface(context.active_object):
            cls.poll_message_set("Select a QuadLoft surface")
            return False
        return context.mode == "OBJECT"


class QUADLOFTLITE_OT_create(bpy.types.Operator):
    """Make a live quad surface from the selected curves: one patch or a loft"""

    bl_idname = "quadloft_lite.create"
    bl_label = "Create Surface"
    bl_options = {"REGISTER", "UNDO"}

    # SKIP_SAVE: a plain button must not repeat the mode of the last Loft Only
    mode: bpy.props.EnumProperty(name="Mode", items=props.MODES, default="AUTO", options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        if not any(o.type == "CURVE" for o in context.selected_objects):
            cls.poll_message_set("Select curve objects")
            return False
        return context.mode == "OBJECT"

    def execute(self, context):
        other = [o.name for o in context.selected_objects if o.type in {"FONT", "SURFACE", "CURVES"}]
        if other:
            self.report({"ERROR"}, "Only curve objects are supported (Object > Convert > Curve): %s" % ", ".join(other))
            return {"CANCELLED"}
        sources = sorted((o for o in context.selected_objects if is_curve(o)), key=lambda o: o.name)
        try:
            obj, _result = live.create(context, sources, mode=self.mode)
        except surface.Refusal as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        except Exception as error:  # live.create has removed the new object already
            traceback.print_exc()
            self.report({"ERROR"}, "QuadLoft could not build this: %r. Use Report a bug on the QuadLoft Lite tab" % error)
            return {"CANCELLED"}
        _finish(self, context, obj)
        return {"FINISHED"}


class QUADLOFTLITE_OT_refresh(Base, bpy.types.Operator):
    """Rebuild from the curves and recompute densities and the loft order"""

    bl_idname = "quadloft_lite.refresh"
    bl_label = "Refresh"

    def execute(self, context):
        obj = context.active_object
        live._find_legacy_auto(obj)  # an old surface that no load handler saw: appended, or the add-on updated
        pinned = live._load(obj.quadloft_lite).get("pinned")
        drop = ["counts", "links", "node_at", "kind", "winding"] + ([] if pinned else ["order"])
        live.forget(obj.quadloft_lite, drop)
        if live.rebuild_safe(obj) is None:
            self.report({"ERROR"}, obj.quadloft_lite.error or obj.quadloft_lite.status)
            return {"CANCELLED"}
        _finish(self, context, obj)
        return {"FINISHED"}


class QUADLOFTLITE_OT_freeze(Base, bpy.types.Operator):
    """Keep the mesh and cut the link to the curves"""

    bl_idname = "quadloft_lite.freeze"
    bl_label = "Freeze"

    def execute(self, context):
        q = context.active_object.quadloft_lite
        q.sources.clear()
        q.sections.clear()
        for name in ("data", "status", "warnings", "error"):
            setattr(q, name, "")
        self.report({"INFO"}, "Frozen: now an ordinary mesh")
        return {"FINISHED"}


class QUADLOFTLITE_OT_relink(Base, bpy.types.Operator):
    """Use the selected curves as the new sources of the active surface"""

    bl_idname = "quadloft_lite.relink"
    bl_label = "Re-link"

    def execute(self, context):
        obj = context.active_object
        q = obj.quadloft_lite
        sources = sorted((o for o in context.selected_objects if is_curve(o)), key=lambda o: o.name)
        if not sources:
            self.report({"ERROR"}, "Select the new curves, then the surface last")
            return {"CANCELLED"}
        old = [item.obj for item in q.sources]
        data = q.data
        sections = [(it.src, it.spline, it.label, it.enabled, it.flip) for it in q.sections]
        q.sources.clear()
        for source in sources:
            q.sources.add().obj = source
        kept = live._load(q)
        q.data = ""
        live._store(q, {k: kept[k] for k in ("edge_manual", "legacy_auto") if k in kept})
        q.sections.clear()
        if live.rebuild_safe(obj) is None:
            message = q.error
            q.sources.clear()
            for source in old:
                q.sources.add().obj = source
            q.data = data
            live.restore_sections(q, sections)
            live.rebuild_safe(obj)
            self.report({"ERROR"}, message)
            return {"CANCELLED"}
        _finish(self, context, obj)
        return {"FINISHED"}


class QUADLOFTLITE_OT_remove(Base, bpy.types.Operator):
    """Delete the surface object and keep the curves"""

    bl_idname = "quadloft_lite.remove"
    bl_label = "Remove"

    def execute(self, context):
        obj = context.active_object
        me = obj.data
        bpy.data.objects.remove(obj)
        if not me.users:
            bpy.data.meshes.remove(me)
        return {"FINISHED"}


class QUADLOFTLITE_OT_select_sources(Base, bpy.types.Operator):
    """Select the curves this surface is built from"""

    bl_idname = "quadloft_lite.select_sources"
    bl_label = "Select Curves"

    def execute(self, context):
        obj = context.active_object
        sources = [s for s in live.sources_of(obj) if s is not None and s.visible_get()]
        if not sources:
            self.report({"ERROR"}, "The source curves are hidden or deleted")
            return {"CANCELLED"}
        obj.select_set(False)
        for source in sources:
            source.select_set(True)
        context.view_layer.objects.active = sources[0]
        return {"FINISHED"}


class QUADLOFTLITE_OT_section_move(Base, bpy.types.Operator):
    """Move this section in the loft order"""

    bl_idname = "quadloft_lite.section_move"
    bl_label = "Move Section"

    direction: bpy.props.EnumProperty(items=[("UP", "Up", ""), ("DOWN", "Down", "")])

    def execute(self, context):
        obj = context.active_object
        q = obj.quadloft_lite
        i = q.section_index
        j = i + (-1 if self.direction == "UP" else 1)
        if not (0 <= i < len(q.sections) and 0 <= j < len(q.sections)):
            return {"CANCELLED"}
        q.sections.move(i, j)
        q.section_index = j
        d = live._load(q)
        d["pinned"] = True
        d.pop("winding", None)
        d.pop("counts", None)
        live._store(q, d)
        live.rebuild_safe(obj)
        return {"FINISHED"}


CLASSES = (QUADLOFTLITE_OT_create, QUADLOFTLITE_OT_refresh, QUADLOFTLITE_OT_freeze, QUADLOFTLITE_OT_relink, QUADLOFTLITE_OT_remove, QUADLOFTLITE_OT_select_sources, QUADLOFTLITE_OT_section_move)
