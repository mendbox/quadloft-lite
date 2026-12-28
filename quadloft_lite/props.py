# SPDX-License-Identifier: GPL-3.0-or-later
"""Settings stored on the surface object (Object.quadloft_lite)."""
import bpy

from . import live


MODES = [("AUTO", "Auto", "Decide from how the curves meet"),
         ("PATCH", "Patch", "Fill the space between boundary curves"),
         ("LOFT", "Loft", "Skin through the curves as cross sections")]


ORDER = [("POSITION", "Position", "Order sections by where they are"),
         ("NAME", "Name", "Order sections by curve name")]


DENSITY = [("EDGE", "Edge Size", "Target length of a quad edge"),
           ("COUNTS", "Counts", "Number of quads along U and V (single patch or loft)")]


def _changed(*drop):
    """Rebuild after a setting changed; `drop` names the remembered data that is no longer valid."""
    def update(self, context):
        live.setting_changed(self.id_data, drop)
    return update


def _edge_changed(self, context):
    live.edge_typed(self)
    live.setting_changed(self.id_data, ())


def _enabled_changed(self, context):
    live.setting_changed(self.id_data, ("winding", "counts"))


def _flip_changed(self, context):
    live.setting_changed(self.id_data, ("winding",))


def _order_changed(self, context):
    live.setting_changed(self.id_data, ("order", "pinned", "counts", "winding"))


class QuadLoftLiteSource(bpy.types.PropertyGroup):
    obj: bpy.props.PointerProperty(type=bpy.types.Object)


class QuadLoftLiteSection(bpy.types.PropertyGroup):
    src: bpy.props.IntProperty()
    spline: bpy.props.IntProperty()
    label: bpy.props.StringProperty()
    enabled: bpy.props.BoolProperty(name="Use", default=True, update=_enabled_changed,
                                    description="Include this curve in the loft")
    flip: bpy.props.BoolProperty(name="Reverse", update=_flip_changed,
                                 description="Run this section the other way round")


class QuadLoftLiteSettings(bpy.types.PropertyGroup):
    sources: bpy.props.CollectionProperty(type=QuadLoftLiteSource)
    sections: bpy.props.CollectionProperty(type=QuadLoftLiteSection)
    section_index: bpy.props.IntProperty()
    data: bpy.props.StringProperty()      # what the last build decided, as JSON
    status: bpy.props.StringProperty()
    warnings: bpy.props.StringProperty()  # one per line
    error: bpy.props.StringProperty()
    mode: bpy.props.EnumProperty(name="Mode", items=MODES, default="AUTO",
                                 update=_changed("kind", "links", "node_at", "counts", "winding", "order"))
    cyclic: bpy.props.BoolProperty()      # the sections of the last build are closed curves
    order_by: bpy.props.EnumProperty(name="Order", items=ORDER, default="POSITION", update=_order_changed)
    twist: bpy.props.FloatProperty(name="Twist", subtype="ANGLE", default=0.0, soft_min=-6.2831853,
                                   soft_max=6.2831853, min=-62.831853, max=62.831853, update=_changed(),
                                   description="Turn the sections progressively from start to end")
    density: bpy.props.EnumProperty(name="Density", items=DENSITY, default="EDGE", update=_changed("counts"))
    edge_size: bpy.props.FloatProperty(name="Edge Size", min=0.0, soft_min=0.001, max=1e6, default=0.0,
                                       subtype="DISTANCE", update=_edge_changed,
                                       description="Target quad edge length (0 = automatic)")
    u: bpy.props.IntProperty(name="U", default=16, min=1, max=256, update=_changed("counts"))
    v: bpy.props.IntProperty(name="V", default=16, min=1, max=256, update=_changed("counts"))
    smooth: bpy.props.FloatProperty(name="Smoothness", default=1.0, min=0.0, max=1.0, subtype="FACTOR",
                                    update=_changed(), description="0 = straight blend, 1 = smooth")
    closed: bpy.props.BoolProperty(name="Closed Loft", update=_changed("counts", "winding"),
                                   description="Connect the last section back to the first")
    join: bpy.props.FloatProperty(name="Join Distance", min=0.0, max=1e6, default=0.0, subtype="DISTANCE",
                                  update=_changed("kind", "links", "node_at", "counts", "winding"),
                                  description="How far apart curve ends may be and still join (0 = automatic)")
    flip: bpy.props.BoolProperty(name="Flip Normals", update=_changed())
    shade_smooth: bpy.props.BoolProperty(name="Shade Smooth", default=True, update=_changed())
    live: bpy.props.BoolProperty(name="Live", default=True, update=_changed(),
                                 description="Follow the curves while they are edited")


CLASSES = (QuadLoftLiteSource, QuadLoftLiteSection, QuadLoftLiteSettings)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Object.quadloft_lite = bpy.props.PointerProperty(type=QuadLoftLiteSettings)


def unregister():
    del bpy.types.Object.quadloft_lite
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
