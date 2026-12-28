# SPDX-License-Identifier: GPL-3.0-or-later
try:
    import bpy
except ImportError:  # pure modules are also tested under system Python
    bpy = None

if bpy is not None:
    from . import examples, live, ops, props, ui

    def register():
        props.register()
        for cls in ops.CLASSES:
            bpy.utils.register_class(cls)
        ui.register()
        examples.register()
        live.register()

    def unregister():
        live.unregister()
        examples.unregister()
        ui.unregister()
        for cls in reversed(ops.CLASSES):
            bpy.utils.unregister_class(cls)
        props.unregister()
