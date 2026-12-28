# SPDX-License-Identifier: GPL-3.0-or-later
"""Sidebar tab, section list, locked buttons of the full version and menu entry."""
import json
import textwrap

import bpy

from . import feedback, ops, upsell
from .const import TAB


def _message(layout, text, icon, width=36):
    column = layout.column(align=True)
    for i, line in enumerate(textwrap.wrap(text, width)):
        column.label(text=line, icon=icon if i == 0 else "BLANK1")


class QUADLOFTLITE_UL_sections(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_property, index=0, flt_flag=0):
        row = layout.row(align=True)
        row.prop(item, "enabled", text="")
        row.label(text=item.label)
        row.prop(item, "flip", text="", icon="ARROW_LEFTRIGHT", emboss=item.flip)


class Panel:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = TAB


class QUADLOFTLITE_PT_main(Panel, bpy.types.Panel):
    bl_label = "QuadLoft Lite"

    def draw(self, context):
        layout = self.layout
        obj = context.active_object
        edited = None
        if obj is not None and obj.type == "CURVE" and obj.mode == "EDIT":  # keep the settings at hand
            edited = next((o for o in bpy.data.objects
                           if ops.is_surface(o) and any(item.obj == obj for item in o.quadloft_lite.sources)), None)
        if ops.is_surface(obj):
            self.draw_surface(layout, obj)
            layout.menu("QUADLOFTLITE_MT_examples", icon="FILE_NEW")
        elif edited:
            layout.label(text=edited.name, icon="SURFACE_DATA")
            self.draw_surface(layout, edited, buttons=False)
        else:
            column = layout.column()
            column.scale_y = 1.6
            column.operator("quadloft_lite.create", icon="SURFACE_DATA")
            column = layout.column(align=True)
            column.operator("quadloft_lite.create", text="Loft Only").mode = "LOFT"
            column.operator("quadloft_lite.create", text="Patch Only").mode = "PATCH"
            layout.menu("QUADLOFTLITE_MT_examples", icon="FILE_NEW")
            if not any(o.type == "CURVE" for o in context.selected_objects):
                _message(layout, "Select curve objects, then press Create Surface", "INFO")
        layout.separator()
        upsell.draw_locked(layout, "Shapes", "SURFACE_DATA", ("Sweep Along a Curve", "Curve Network",
                                                              "Split at Touch"))
        upsell.draw_locked(layout, "Finishing", "MODIFIER", ("Mirror X Y Z", "Snap to Points", "Caps", "UV Map"))
        upsell.draw_full(layout)
        layout.separator()
        feedback.draw(layout)

    def draw_surface(self, layout, obj, buttons=True):
        q = obj.quadloft_lite
        if q.error:
            box = layout.box()
            box.alert = True
            _message(box, q.error, "ERROR")
        if q.status:
            _message(layout, q.status, "CHECKMARK")
        if q.warnings:
            box = layout.box()
            for warning in q.warnings.splitlines():
                _message(box, warning, "INFO")
        layout.use_property_split = True
        layout.use_property_decorate = False
        layout.prop(q, "mode")
        layout.prop(q, "density")
        if q.density == "COUNTS":
            row = layout.column(align=True)
            row.prop(q, "u")
            row.prop(q, "v")
        else:
            layout.prop(q, "edge_size")
            auto = json.loads(q.data).get("auto_edge") if q.data else 0.0
            if auto:
                units = bpy.context.scene.unit_settings
                text = bpy.utils.units.to_string(units.system, "LENGTH", auto * units.scale_length, precision=4)
                layout.row().label(text="Automatic: %s" % text.strip(), icon="BLANK1")
        layout.prop(q, "smooth")
        loft = bool(q.sections)
        if loft:
            layout.prop(q, "order_by")
            layout.prop(q, "closed")
            if q.cyclic:
                layout.prop(q, "twist")
        else:
            layout.prop(q, "join", text="Join (0 = auto)")
        layout.prop(q, "flip")
        layout.prop(q, "shade_smooth")
        layout.prop(obj, "show_wire", text="Show Wire")
        layout.prop(q, "live")
        layout.use_property_split = False
        if loft:
            layout.label(text="Sections")
            row = layout.row()
            row.template_list("QUADLOFTLITE_UL_sections", "", q, "sections", q, "section_index", rows=4)
            column = row.column(align=True)
            column.operator("quadloft_lite.section_move", text="", icon="TRIA_UP").direction = "UP"
            column.operator("quadloft_lite.section_move", text="", icon="TRIA_DOWN").direction = "DOWN"
        if not buttons:
            return
        column = layout.column(align=True)
        row = column.row(align=True)
        row.operator("quadloft_lite.refresh", icon="FILE_REFRESH")
        row.operator("quadloft_lite.freeze", icon="FREEZE")
        row = column.row(align=True)
        row.operator("quadloft_lite.relink", icon="LINKED")
        row.operator("quadloft_lite.remove", icon="TRASH")
        column.operator("quadloft_lite.select_sources", icon="RESTRICT_SELECT_OFF")
        if q.live:
            _message(layout, "Hand edits of this mesh are overwritten. Freeze first.", "BLANK1")


def menu(self, context):
    self.layout.operator("quadloft_lite.create", text="QuadLoft Lite Surface", icon="SURFACE_DATA")


CLASSES = upsell.classes + (QUADLOFTLITE_UL_sections, QUADLOFTLITE_PT_main)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.VIEW3D_MT_object_convert.append(menu)


def unregister():
    bpy.types.VIEW3D_MT_object_convert.remove(menu)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
