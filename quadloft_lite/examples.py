# SPDX-License-Identifier: GPL-3.0-or-later
"""Ready examples: curves made here, then an ordinary live surface the user can take apart."""
import math
import traceback

import bpy

from . import live, surface


def _curve(collection, name, points, cyclic=False, at=(0, 0, 0)):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = 0.012
    spline = cu.splines.new("BEZIER")
    spline.bezier_points.add(len(points) - 1)
    for p, co in zip(spline.bezier_points, points):
        p.handle_left_type = p.handle_right_type = "AUTO"
        p.co = co
    spline.use_cyclic_u = cyclic
    obj = bpy.data.objects.new(name, cu)
    obj.location = at
    collection.objects.link(obj)
    return obj


def _hood(c, at):
    w = lambda v: 1.9 - 0.45 * v

    def p(u, v):
        return ((u - 0.5) * 2 * w(v), (v - 0.5) * 3.2,
                0.55 * math.sin(math.pi * u) * (1 - 0.25 * v) + 0.28 * math.sin(math.pi * v * 0.8))

    steps = [i / 6 for i in range(7)]
    return [_curve(c, "Front", [p(t, 0) for t in steps], at=at), _curve(c, "Back", [p(t, 1) for t in steps], at=at),
            _curve(c, "Left", [p(0, t) for t in steps], at=at), _curve(c, "Right", [p(1, t) for t in steps], at=at)], {}


def _vase(c, at):
    profile = [(0.0, 0.70), (0.55, 1.15), (1.15, 1.25), (1.75, 0.82), (2.25, 0.48), (2.75, 0.52), (3.15, 0.78)]
    return [_curve(c, "Ring %d" % (k + 1), [(r * math.cos(a), r * math.sin(a), z)
                                           for a in (math.tau * i / 8 for i in range(8))], True, at)
            for k, (z, r) in enumerate(profile)], {}


def _hull(c, at):
    stations = ((-3.0, 0.12, 0.35, 0.75), (-1.6, 1.0, 1.05, 0.2), (0.1, 1.35, 1.2, 0.0), (1.7, 1.15, 1.05, 0.1),
                (3.0, 0.75, 0.7, 0.35))
    out = [_curve(c, "Station %d" % (k + 1), [(beam * math.sin(t * math.pi / 2), y,
                                               lift + depth * (1 - math.cos(t * math.pi / 2)))
                                              for t in (0, 0.25, 0.5, 0.75, 1.0)], at=at)
           for k, (y, beam, depth, lift) in enumerate(stations)]
    return out, {"edge_size": 0.15}


EXAMPLES = (("HOOD", "Car Hood (4 curves)", _hood), ("VASE", "Vase (loft)", _vase),
            ("HULL", "Boat Hull Side (loft)", _hull))


class QUADLOFTLITE_OT_example(bpy.types.Operator):
    """Add ready curves with a live surface at the 3D cursor, to see how it is set up"""

    bl_idname = "quadloft_lite.example"
    bl_label = "Add Example"
    bl_options = {"REGISTER", "UNDO"}

    name: bpy.props.EnumProperty(name="Example", items=[(key, label, "") for key, label, _ in EXAMPLES])

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def execute(self, context):
        label, make = next((label, make) for key, label, make in EXAMPLES if key == self.name)
        collection = bpy.data.collections.new("QuadLoft " + label.split(" (")[0])
        context.scene.collection.children.link(collection)
        curves, settings = make(collection, tuple(context.scene.cursor.location))
        context.view_layer.update()
        for o in context.selected_objects:
            o.select_set(False)
        try:
            obj, _result = live.create(context, curves, **settings)
        except surface.Refusal as error:
            for o in curves:
                bpy.data.curves.remove(o.data)
            bpy.data.collections.remove(collection)
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        except Exception as error:
            traceback.print_exc()
            for o in curves:
                bpy.data.curves.remove(o.data)
            bpy.data.collections.remove(collection)
            self.report({"ERROR"}, "QuadLoft could not build this: %r. Use Report a bug on the QuadLoft tab" % error)
            return {"CANCELLED"}
        collection.objects.link(obj)
        for other in list(obj.users_collection):
            if other != collection:
                other.objects.unlink(obj)
        obj.select_set(True)
        context.view_layer.objects.active = obj
        for warning in obj.quadloft_lite.warnings.splitlines():
            self.report({"WARNING"}, warning)
        self.report({"INFO"}, "%s: %s" % (label, obj.quadloft_lite.status))
        return {"FINISHED"}


class QUADLOFTLITE_MT_examples(bpy.types.Menu):
    bl_label = "Examples"

    def draw(self, context):
        for key, label, _make in EXAMPLES:
            self.layout.operator("quadloft_lite.example", text=label).name = key


CLASSES = (QUADLOFTLITE_OT_example, QUADLOFTLITE_MT_examples)


def add_menu(self, context):
    self.layout.menu("QUADLOFTLITE_MT_examples", text="QuadLoft Lite Examples", icon="SURFACE_DATA")


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.VIEW3D_MT_add.append(add_menu)


def unregister():
    bpy.types.VIEW3D_MT_add.remove(add_menu)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
