import base64
import itertools
import math
import time
import zlib
from types import SimpleNamespace

import blf
import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

KEYMAP_NAME = "Sculpt Curves"
TOOL_REGIONS = {'TOOLS', 'ASSET_SHELF'}

HUD_X = 8
HUD_TOP = 285
BUTTON_WIDTH = 38
BUTTON_HEIGHT = 33
BUTTON_GAP = 3
BUTTON_RADIUS = 4
ICON_SIZE = 24
ICON_PIXELS = 48

IDLE_BACKGROUND = (0.22, 0.22, 0.22, 0.95)
HOVER_BACKGROUND = (0.30, 0.30, 0.30, 0.95)
WHITE = (1.0, 1.0, 1.0, 1.0)

TOOLTIP_DELAY = 0.5
TOOLTIP_FONT_SIZE = 12
TOOLTIP_PADDING_X = 12
TOOLTIP_PADDING_Y = 8
TOOLTIP_RADIUS = 5
TOOLTIP_BACKGROUND = (0.098, 0.098, 0.102, 0.98)
TOOLTIP_TEXT = (0.92, 0.92, 0.92, 1.0)

BUTTONS = (
    {
        "mode": 'POINT',
        "icon": "point",
        "label": "Vertex Rotation",
        "active": (0.28, 0.45, 0.70, 1.0),
        "tint": (0.35, 0.85, 1.00, 1.0),
    },
    {
        "mode": 'WHOLE',
        "icon": "whole",
        "label": "Line Rotation",
        "active": (0.80, 0.42, 0.10, 1.0),
        "tint": (1.00, 0.62, 0.22, 1.0),
    },
)

ICON_ALPHA = {
    "point": "eNrNVU1IVFEUPvfc+woRxlbViDigwQQl4XooKVeDBEIWWBHajwXZxkVE7Wpnq2BmYZBBi2gXFQkhaCmE/QwUYha4DgmEaXK0eT/3dN9z5s17M++NL2jR4fF+7jv3O9/5vQARhDFEBlElSJULwcPA1dUSP7gLPNvQvdVrx56/X15d/9HKmGexL5vtg0CKHCZJyTBoHvRxe2m81gLj3P6596ep6zPt7l8OaTKUUBp4oIEHUqF9a8PyBgETlkFkWBPq1RvE2ONMkwol20dPRjboLTTWF3CJKKXgEe4dglGTTpfNO3wkWTV8EOeN2SY7+OrS4IPMVSKEcJekJf3+IrT+oisVi4Jdp/wecDcMrNNDHxu1ljSot2KRw1Ey91cAGcIiTYHw4ydNOlLV7/HoK82M/BzzlQpCYoNGscIHzlEh7maUw2HavNCRgGqOGROLcgY0Z4FpMG3lPBWB+MbI68UX8arPHIbp9wCoQuRCU+900eOggON2SdCnZheEIV+gwqmtj6ECfWn2sBWQIV3KkkqKqBroWiN6Odh77OxTouUOb7gR5qRp5/g2Cm+IpqgsrxK+7Ai4TyVS+GdgZ7V1EPDy/PeSufbxfE17IDtQtGHkUre3dexnS2dyt5Mif5NCKqcX3xm0euLqzZQbViZY2Ze6rgbobId+x4qvdcJmAzowg1I3dJP6gW8/ZRAFjpDTCs8i6DthumO3jkmzwdOivld7SDfVllv+4g6fZfDI9rfUFg3f9uHGwteiHIqIv8XqtVzawSIOWMY1uCZld0RCTm105WksOiEGfEVO/oUDCNObcxiZj+r+LK0Ai3yiCMhS8WRkh+3xbsn68R5aE2k1S2XYeA9gEziu/5n+NsdNsL9Bx1mDBIcflxDWytHrrfFx/5/JH5lfLNY=",
    "whole": "eNrllUtIVFEYx//ncSsxtE2WUgkWaJTEFBQmPieiNmGpQRGi9gbbtLBFq3YRbQJbFGWLIFoVBAWmaGKEWUGQJZHbwgLJRrFxvHO/ztznmdR7bd3H5ced4X++1z3nO8AyjDHOGZZr/yC1nasnv3D7GrDlqfOejIxNzPwoYq5eiL+ZZQLdpKwNRhAu+wl8Z5ZzrP9lplL9m9SbLd8XV/Uj7nNhgLuWCvB5A7cX1BDVAXUBhd/EvAddOaqVbAs9PDNLr5wADZbVCBwJKF29xGmiSrWc48YOdJh03Hal/FcBtQE9/5wPzQ/kcKcmA2+sd3aHKoiagb2WT9c/R9E0nfN+SdZJU+syK9W/VxUTHpmvL52nuBdNqNrMskwF7CP1qtijAX29SdWBvsbRS9y03ucLdPl0vyNH8Sx1cC8ftFCiUOUjUEXJVuiUbjvlB6sfhr2aGehNO/Vy/jI9spoJn7mMuym0UbIJUgohDfVOp2xPArsp9QhsT0Dh+ORimBJHnXxaE/Qp19nYAteIrgDXAzpfXqB8kujpsXj9icdEYyVuJ5jgfZS+bWDA4y3utEW16Bm51lPsNU5VtqqPqLeAv/D4fK1TNAc/O/Rtzpx82w5fnnlbeY9oPIb7Hr/EnO2e0eRvLi3IVJN95C6Z9L0Slz1OVDoRmGRus7JPncDhOZppQrPH6QZv6yw+GyT2TxE14qDPQxBhB1ti51f6uQ27fJZl5bzADFTM0GuuMWLyGDhP1M40hmekxsEwTeRxGZCFBhCoTdJJ6JThkxKD6dEVTCcL79EFy4pBJw/3Xz5FF6FThg9XMW51g2uMKqDn96DSBAwf4hJ3aNzgGhFRcCdNb4TOCH0LmVuhk0fpUyXQGaFvs8wD0CnCd0Q1UT10iojrLR5x3Sxyey5xnS2RUvh1+b/ZHw/efTs=",
}

STATE = SimpleNamespace(
    active_mode=None,
    hover=None,
    hover_since=0.0,
    tooltip_blocked=False,
    saved_show_brush=None,
    draw_handle=None,
    textures={},
)


def ui_scale():
    try:
        return float(bpy.context.preferences.view.ui_scale)
    except Exception:
        return 1.0


def window_region(context):
    area = context.area
    if area:
        for region in area.regions:
            if region.type == 'WINDOW':
                return region
    return context.region


def button_rects(context):
    scale = ui_scale()
    height = window_region(context).height
    width = BUTTON_WIDTH * scale
    button_height = BUTTON_HEIGHT * scale
    gap = BUTTON_GAP * scale
    x = round(HUD_X * scale)
    top = height - round(HUD_TOP * scale)
    first = (x, round(top - button_height), round(width), round(button_height))
    second = (x, round(top - 2 * button_height - gap), round(width), round(button_height))
    return first, second


def point_in_rect(px, py, rect):
    x, y, w, h = rect
    return x <= px <= x + w and y <= py <= y + h


def hovered_button(rects, mx, my):
    for index, rect in enumerate(rects):
        if point_in_rect(mx, my, rect):
            return index
    return None


def mouse_location(context, event):
    area = context.area
    if area is None:
        return 'outside'
    mx, my = event.mouse_x, event.mouse_y
    if not (area.x <= mx < area.x + area.width and area.y <= my < area.y + area.height):
        return 'outside'
    for region in area.regions:
        if region.type != 'WINDOW' and region.width > 1 and region.height > 1:
            if region.x <= mx < region.x + region.width and region.y <= my < region.y + region.height:
                return 'toolbar' if region.type in TOOL_REGIONS else 'ui'
    return 'viewport'


def tool_signature(context):
    tool_id = None
    brush_name = None
    try:
        tool = context.workspace.tools.from_space_view3d_mode(context.mode, create=False)
        tool_id = tool.idname if tool else None
    except Exception:
        pass
    try:
        brush = context.tool_settings.curves_sculpt.brush
        brush_name = brush.name if brush else None
    except Exception:
        pass
    return (tool_id, brush_name)


def set_hover(index):
    if index == STATE.hover:
        return
    STATE.hover = index
    STATE.hover_since = time.monotonic()
    STATE.tooltip_blocked = False
    if index is not None and not bpy.app.timers.is_registered(tooltip_timer):
        bpy.app.timers.register(tooltip_timer, first_interval=TOOLTIP_DELAY)


def block_tooltip():
    STATE.tooltip_blocked = True


def tooltip_visible():
    if STATE.hover is None or STATE.tooltip_blocked:
        return False
    return time.monotonic() - STATE.hover_since >= TOOLTIP_DELAY


def tooltip_timer():
    if STATE.hover is None or STATE.tooltip_blocked:
        return None
    remaining = TOOLTIP_DELAY - (time.monotonic() - STATE.hover_since)
    if remaining > 0.0:
        return remaining + 0.01
    manager = bpy.context.window_manager
    if manager:
        for window in manager.windows:
            for area in window.screen.areas:
                if area.type == 'VIEW_3D':
                    area.tag_redraw()
    return None


def hide_native_cursor(context):
    if STATE.saved_show_brush is not None:
        return
    try:
        paint = context.tool_settings.curves_sculpt
        STATE.saved_show_brush = bool(paint.show_brush)
        paint.show_brush = False
    except Exception:
        STATE.saved_show_brush = None


def restore_native_cursor(context=None):
    value = STATE.saved_show_brush
    if value is None:
        return
    STATE.saved_show_brush = None
    for source in (context, bpy.context):
        if source is None:
            continue
        try:
            source.tool_settings.curves_sculpt.show_brush = value
            return
        except Exception:
            continue


def read_selection(curves, starts, lengths):
    attribute = curves.attributes.get(".selection")
    if attribute is None:
        return None, None
    try:
        size = len(attribute.data)
        values = [False] * size if attribute.data_type == 'BOOLEAN' else [0.0] * size
        attribute.data.foreach_get("value", values)
        values = np.asarray(values, dtype=np.float64)
        if attribute.domain == 'CURVE':
            return np.repeat(values, lengths), values
        return values, np.maximum.reduceat(values, starts)
    except Exception:
        return None, None


def mirror_variants(curves):
    axes = [
        index
        for index, name in enumerate(("use_mirror_x", "use_mirror_y", "use_mirror_z"))
        if getattr(curves, name, False)
    ]
    variants = []
    for flags in itertools.product((False, True), repeat=len(axes)):
        flip = np.ones(3)
        for axis, enabled in zip(axes, flags):
            if enabled:
                flip[axis] = -1.0
        variants.append((flip, -1.0 if sum(flags) % 2 else 1.0))
    return variants


def build_stroke_cache(curves):
    position = curves.attributes.get("position")
    curve_count = len(curves.curves)
    if position is None or curve_count == 0:
        return None
    count = len(position.data)
    if count == 0:
        return None

    points = np.empty(count * 3, dtype=np.float32)
    position.data.foreach_get("vector", points)

    tilt = curves.attributes.get("tilt")
    if tilt is None:
        tilt = curves.attributes.new(name="tilt", type='FLOAT', domain='POINT')
    tilts = np.empty(count, dtype=np.float32)
    tilt.data.foreach_get("value", tilts)

    starts = np.empty(curve_count, dtype=np.int32)
    lengths = np.empty(curve_count, dtype=np.int32)
    try:
        curves.curves.foreach_get("first_point_index", starts)
        curves.curves.foreach_get("points_length", lengths)
    except Exception:
        for index, curve in enumerate(curves.curves):
            starts[index] = curve.first_point_index
            lengths[index] = curve.points_length

    point_weight, curve_weight = read_selection(curves, starts, lengths)
    return SimpleNamespace(
        points=points.reshape(count, 3).astype(np.float64),
        tilts=tilts,
        starts=starts,
        lengths=lengths,
        point_weight=point_weight,
        curve_weight=curve_weight,
        variants=mirror_variants(curves),
    )


def screen_distances(points, matrix, width, height, center):
    rows = matrix[[0, 1, 3]]
    values = points @ rows[:, :3].T + rows[:, 3]
    w = values[:, 2]
    visible = w > 0.0
    safe_w = np.where(visible, w, 1.0)
    sx = width * 0.5 * (1.0 + values[:, 0] / safe_w)
    sy = height * 0.5 * (1.0 + values[:, 1] / safe_w)
    distance = np.hypot(sx - center[0], sy - center[1])
    return np.where(visible, distance, np.inf)


def vertex_gain(distance, radius, weight):
    gain = np.where(distance <= radius, 1.0 - distance / radius, 0.0)
    if weight is not None:
        gain = gain * weight
    return gain


def line_gain(distance, radius, starts, lengths, weight):
    nearest = np.minimum.reduceat(distance, starts)
    root = distance[starts]
    reference = np.where(np.isfinite(root), root, nearest)
    falloff = np.maximum(0.25, 1.0 - np.minimum(reference, radius) / radius)
    gain = np.where(nearest <= radius, falloff, 0.0)
    if weight is not None:
        gain = gain * weight
    return np.repeat(gain, lengths)


class HCR_OT_rotate(bpy.types.Operator):
    bl_idname = "hcr.rotate"
    bl_label = "Hair Curves Rotation"
    bl_options = {'INTERNAL'}

    whole_curve: bpy.props.BoolProperty(default=False)
    radius: bpy.props.FloatProperty(default=80.0, min=10.0, max=500.0)
    strength: bpy.props.FloatProperty(default=0.03, min=0.001, max=0.5)

    _handle = None
    _closed = True

    def invoke(self, context, event):
        area = context.area
        obj = context.object
        if area is None or area.type != 'VIEW_3D':
            return {'CANCELLED'}
        if obj is None or obj.type != 'CURVES' or context.mode != 'SCULPT_CURVES':
            return {'CANCELLED'}

        STATE.active_mode = 'WHOLE' if self.whole_curve else 'POINT'
        self.mouse_pos = Vector((event.mouse_region_x, event.mouse_region_y))
        self.resize_center = Vector((event.mouse_region_x, event.mouse_region_y))
        self.resize_origin = (event.mouse_x, event.mouse_y)
        self.resize_start_radius = self.radius
        self.last_x = event.mouse_region_x
        self.is_dragging = False
        self.resizing = False
        self.stroke_modified = False
        self.show_circle = True
        self.cache = None
        self.area_ptr = area.as_pointer()
        self.start_signature = tool_signature(context)
        self._closed = False
        hide_native_cursor(context)
        self._handle = bpy.types.SpaceView3D.draw_handler_add(
            self.draw_circle, (), 'WINDOW', 'POST_PIXEL'
        )
        context.window_manager.modal_handler_add(self)
        area.tag_redraw()
        return {'RUNNING_MODAL'}

    def cleanup(self, context):
        if self._closed:
            return
        self._closed = True
        STATE.active_mode = None
        restore_native_cursor(context)
        if self._handle is not None:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(self._handle, 'WINDOW')
            except Exception:
                pass
            self._handle = None
        if context is not None and getattr(context, "area", None):
            context.area.tag_redraw()

    def finish(self, context):
        self.end_stroke()
        self.cleanup(context)
        return {'FINISHED'}

    def cancel(self, context):
        self.cleanup(context)

    def end_resize(self, context):
        self.resizing = False
        self.last_x = self.mouse_pos.x
        try:
            context.window.cursor_warp(*self.resize_origin)
        except Exception:
            pass

    def end_stroke(self):
        self.cache = None
        if getattr(self, "stroke_modified", False):
            self.stroke_modified = False
            try:
                bpy.ops.ed.undo_push(message="Hair Curves Rotation")
            except Exception:
                pass

    def draw_circle(self):
        try:
            if not self.show_circle:
                return
            area = bpy.context.area
            if area is None or area.as_pointer() != self.area_ptr:
                return
            center = self.resize_center if self.resizing else self.mouse_pos
            cx, cy = center.x, center.y
            radius = self.radius
            whole = self.whole_curve
        except ReferenceError:
            return

        vertices = []
        for i in range(49):
            angle = 2.0 * math.pi * i / 48
            vertices.append((cx + radius * math.cos(angle), cy + radius * math.sin(angle)))
        shader = gpu.shader.from_builtin('UNIFORM_COLOR')
        batch = batch_for_shader(shader, 'LINE_STRIP', {"pos": vertices})
        shader.bind()
        shader.uniform_float("color", (1.0, 0.55, 0.1, 0.95) if whole else (0.2, 0.85, 1.0, 0.95))
        batch.draw(shader)

    def begin_stroke(self, context, mx):
        self.is_dragging = True
        self.last_x = mx
        try:
            self.cache = build_stroke_cache(context.object.data)
        except Exception:
            self.cache = None

    def apply_rotation(self, context, delta):
        cache = self.cache
        if cache is None:
            return
        region = window_region(context)
        matrix = np.array(context.region_data.perspective_matrix, dtype=np.float64)
        matrix = matrix @ np.array(context.object.matrix_world, dtype=np.float64)
        center = (self.mouse_pos.x, self.mouse_pos.y)
        radius = self.radius
        amount = delta * self.strength
        changed = False

        for flip, sign in cache.variants:
            distance = screen_distances(cache.points * flip, matrix, region.width, region.height, center)
            if self.whole_curve:
                gain = line_gain(distance, radius, cache.starts, cache.lengths, cache.curve_weight)
            else:
                gain = vertex_gain(distance, radius, cache.point_weight)
            if gain.any():
                cache.tilts += (amount * sign * gain).astype(np.float32)
                changed = True

        if changed:
            curves = context.object.data
            curves.attributes["tilt"].data.foreach_set("value", cache.tilts)
            curves.update_tag()
            context.area.tag_redraw()
            self.stroke_modified = True

    def modal(self, context, event):
        try:
            return self.handle_event(context, event)
        except Exception:
            self.cleanup(context)
            raise

    def handle_event(self, context, event):
        area = context.area
        obj = context.object
        if area is None or obj is None or obj.type != 'CURVES' or context.mode != 'SCULPT_CURVES':
            return self.finish(context)

        area.tag_redraw()

        if not self.is_dragging and tool_signature(context) != self.start_signature:
            return self.finish(context)

        mx, my = event.mouse_region_x, event.mouse_region_y
        self.mouse_pos = Vector((mx, my))
        where = mouse_location(context, event)
        self.show_circle = (where == 'viewport') or self.resizing
        press = event.value == 'PRESS'
        is_press = event.type == 'LEFTMOUSE' and event.value in {'PRESS', 'DOUBLE_CLICK'}

        rects = button_rects(context)
        over = None if where == 'outside' else hovered_button(rects, mx, my)
        set_hover(None if (self.is_dragging or self.resizing) else over)

        if self.resizing and press and event.type in {'ESC', 'RIGHTMOUSE'}:
            self.radius = self.resize_start_radius
            self.end_resize(context)
            return {'RUNNING_MODAL'}

        if event.type == 'ESC' and press:
            return self.finish(context)
        if event.type == 'RIGHTMOUSE' and press and where == 'viewport':
            return self.finish(context)

        if (event.type == 'F' and press and not self.is_dragging
                and (where == 'viewport' or self.resizing)):
            if self.resizing:
                self.end_resize(context)
            else:
                self.resizing = True
                self.resize_center = Vector((mx, my))
                self.resize_origin = (event.mouse_x, event.mouse_y)
                self.resize_start_radius = self.radius
                self.last_x = mx
            return {'RUNNING_MODAL'}

        if self.resizing:
            if event.type == 'MOUSEMOVE':
                self.radius = max(10.0, min(500.0, self.radius + mx - self.last_x))
                self.last_x = mx
                return {'RUNNING_MODAL'}
            if event.type in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER'} and press:
                self.end_resize(context)
                return {'RUNNING_MODAL'}

        if event.type == 'LEFTMOUSE':
            if is_press and over is not None and not self.is_dragging:
                block_tooltip()
                wants_whole = (over == 1)
                if wants_whole == self.whole_curve:
                    return self.finish(context)
                self.whole_curve = wants_whole
                STATE.active_mode = 'WHOLE' if wants_whole else 'POINT'
                return {'RUNNING_MODAL'}

            if event.value == 'RELEASE':
                was_dragging = self.is_dragging
                self.is_dragging = False
                self.end_stroke()
                if was_dragging or over is not None or where == 'viewport':
                    return {'RUNNING_MODAL'}
                return {'PASS_THROUGH'}

            if is_press:
                if where == 'toolbar':
                    self.end_stroke()
                    self.cleanup(context)
                    return {'FINISHED', 'PASS_THROUGH'}
                if where != 'viewport':
                    return {'PASS_THROUGH'}
                self.begin_stroke(context, mx)
                return {'RUNNING_MODAL'}

            if where == 'viewport' or over is not None or self.is_dragging:
                return {'RUNNING_MODAL'}
            return {'PASS_THROUGH'}

        if event.type == 'MOUSEMOVE':
            if self.is_dragging:
                dx = mx - self.last_x
                self.last_x = mx
                if dx:
                    self.apply_rotation(context, dx)
                return {'RUNNING_MODAL'}
            return {'PASS_THROUGH'}

        return {'PASS_THROUGH'}


class HCR_OT_click(bpy.types.Operator):
    bl_idname = "hcr.click"
    bl_label = "Hair Curves Rotation Click"
    bl_options = {'INTERNAL'}

    def invoke(self, context, event):
        if STATE.active_mode is not None:
            return {'PASS_THROUGH'}
        if (context.area and context.area.type == 'VIEW_3D'
                and context.object and context.object.type == 'CURVES'
                and context.mode == 'SCULPT_CURVES'):
            index = hovered_button(button_rects(context), event.mouse_region_x, event.mouse_region_y)
            if index is not None:
                block_tooltip()
                bpy.ops.hcr.rotate('INVOKE_DEFAULT', whole_curve=(index == 1))
                return {'FINISHED'}
        return {'PASS_THROUGH'}


class HCR_OT_hover(bpy.types.Operator):
    bl_idname = "hcr.hover"
    bl_label = "Hair Curves Rotation Hover"
    bl_options = {'INTERNAL'}

    def invoke(self, context, event):
        area = context.area
        if area and context.mode == 'SCULPT_CURVES':
            index = hovered_button(button_rects(context), event.mouse_region_x, event.mouse_region_y)
            if index != STATE.hover:
                set_hover(index)
                area.tag_redraw()
        return {'PASS_THROUGH'}


def get_icon_texture(name):
    texture = STATE.textures.get(name)
    if texture is None:
        try:
            alpha = zlib.decompress(base64.b64decode(ICON_ALPHA[name]))
            pixels = []
            for value in alpha:
                pixels.extend((1.0, 1.0, 1.0, value / 255.0))
            buffer = gpu.types.Buffer('FLOAT', ICON_PIXELS * ICON_PIXELS * 4, pixels)
            texture = gpu.types.GPUTexture((ICON_PIXELS, ICON_PIXELS), format='RGBA8', data=buffer)
        except Exception:
            texture = False
        STATE.textures[name] = texture
    return texture or None


def rounded_rect_fan(x, y, w, h, r, segments=5):
    r = min(r, w / 2, h / 2)
    points = [(x + w / 2, y + h / 2)]
    corners = (
        (x + w - r, y + r, -90),
        (x + w - r, y + h - r, 0),
        (x + r, y + h - r, 90),
        (x + r, y + r, 180),
    )
    for ox, oy, start in corners:
        for i in range(segments + 1):
            angle = math.radians(start + 90.0 * i / segments)
            points.append((ox + r * math.cos(angle), oy + r * math.sin(angle)))
    points.append(points[1])
    return points


def lighten(color, amount=0.06):
    return (
        min(1.0, color[0] + amount),
        min(1.0, color[1] + amount),
        min(1.0, color[2] + amount),
        color[3],
    )


def draw_icon(name, rect, scale, tint):
    texture = get_icon_texture(name)
    if texture is None:
        return False
    x, y, w, h = rect
    size = round(ICON_SIZE * scale)
    ix = round(x + (w - size) / 2)
    iy = round(y + (h - size) / 2)
    shader = gpu.shader.from_builtin('IMAGE_COLOR')
    batch = batch_for_shader(shader, 'TRI_FAN', {
        "pos": ((ix, iy), (ix + size, iy), (ix + size, iy + size), (ix, iy + size)),
        "texCoord": ((0, 0), (1, 0), (1, 1), (0, 1)),
    })
    shader.bind()
    shader.uniform_sampler("image", texture)
    shader.uniform_float("color", tint)
    batch.draw(shader)
    return True


def draw_tooltip(rect, label, scale):
    x, y, w, h = rect
    blf.size(0, max(1, round(TOOLTIP_FONT_SIZE * scale)))
    text_width = blf.dimensions(0, label)[0]
    text_height = blf.dimensions(0, "Hg")[1]
    pad_x = TOOLTIP_PADDING_X * scale
    pad_y = TOOLTIP_PADDING_Y * scale
    box_width = text_width + 2 * pad_x
    box_height = text_height + 2 * pad_y
    left = x + w + 2 * scale
    bottom = y + 3 * scale - box_height

    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    gpu.state.blend_set('ALPHA')
    fan = rounded_rect_fan(left, bottom, box_width, box_height, TOOLTIP_RADIUS * scale)
    batch = batch_for_shader(shader, 'TRI_FAN', {"pos": fan})
    shader.bind()
    shader.uniform_float("color", TOOLTIP_BACKGROUND)
    batch.draw(shader)
    gpu.state.blend_set('NONE')

    blf.color(0, *TOOLTIP_TEXT)
    blf.position(0, left + pad_x, bottom + pad_y, 0)
    blf.draw(0, label)


def draw_hud():
    context = bpy.context
    obj = context.object
    if obj is None or obj.type != 'CURVES' or context.mode != 'SCULPT_CURVES':
        return

    rects = button_rects(context)
    scale = ui_scale()
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    gpu.state.blend_set('ALPHA')

    fallback = []
    for index, (button, rect) in enumerate(zip(BUTTONS, rects)):
        x, y, w, h = rect
        active = STATE.active_mode == button["mode"]
        hovered = STATE.hover == index

        if active:
            background = lighten(button["active"]) if hovered else button["active"]
        else:
            background = HOVER_BACKGROUND if hovered else IDLE_BACKGROUND

        fan = rounded_rect_fan(x, y, w, h, BUTTON_RADIUS * scale)
        batch = batch_for_shader(shader, 'TRI_FAN', {"pos": fan})
        shader.bind()
        shader.uniform_float("color", background)
        batch.draw(shader)

        if not draw_icon(button["icon"], rect, scale, WHITE if active else button["tint"]):
            fallback.append((rect, button["label"][0]))
        shader = gpu.shader.from_builtin('UNIFORM_COLOR')

    gpu.state.blend_set('NONE')

    if fallback:
        blf.size(0, 14)
        blf.color(0, 0.98, 0.98, 0.98, 1.0)
        for (x, y, w, h), letter in fallback:
            blf.position(0, x + w / 2 - 4, y + h / 2 - 5, 0)
            blf.draw(0, letter)

    if STATE.hover is not None and tooltip_visible():
        draw_tooltip(rects[STATE.hover], BUTTONS[STATE.hover]["label"], scale)


@bpy.app.handlers.persistent
def on_save_pre(*args):
    """Restore the user brush-cursor preference before writing the .blend file."""
    if STATE.saved_show_brush is not None:
        try:
            bpy.context.tool_settings.curves_sculpt.show_brush = STATE.saved_show_brush
        except Exception:
            pass


@bpy.app.handlers.persistent
def on_save_post(*args):
    """Re-hide the brush cursor if the rotation modal operator is still active."""
    if STATE.saved_show_brush is not None and STATE.active_mode is not None:
        try:
            bpy.context.tool_settings.curves_sculpt.show_brush = False
        except Exception:
            pass


classes = (HCR_OT_rotate, HCR_OT_click, HCR_OT_hover)
addon_keymaps = []


def register():
    for cls in classes:
        bpy.utils.register_class(cls)

    STATE.draw_handle = bpy.types.SpaceView3D.draw_handler_add(
        draw_hud, (), 'WINDOW', 'POST_PIXEL'
    )

    manager = bpy.context.window_manager
    config = manager.keyconfigs.addon if manager else None
    if config:
        keymap = config.keymaps.new(
            name=KEYMAP_NAME,
            space_type='EMPTY',
            region_type='WINDOW',
        )
        keymap_items = (
            (HCR_OT_click.bl_idname, 'LEFTMOUSE', 'PRESS'),
            (HCR_OT_hover.bl_idname, 'MOUSEMOVE', 'ANY'),
        )
        for operator_id, event_type, event_value in keymap_items:
            keymap_item = keymap.keymap_items.new(
                operator_id, event_type, event_value, head=True
            )
            addon_keymaps.append((keymap, keymap_item))

    bpy.app.handlers.save_pre.append(on_save_pre)
    bpy.app.handlers.save_post.append(on_save_post)


def unregister():
    STATE.active_mode = None
    STATE.hover = None
    restore_native_cursor()

    if bpy.app.timers.is_registered(tooltip_timer):
        bpy.app.timers.unregister(tooltip_timer)

    for handlers, function in (
        (bpy.app.handlers.save_pre, on_save_pre),
        (bpy.app.handlers.save_post, on_save_post),
    ):
        if function in handlers:
            handlers.remove(function)

    # Remove the exact keymap items created by this add-on.
    for keymap, keymap_item in addon_keymaps:
        keymap.keymap_items.remove(keymap_item)
    addon_keymaps.clear()

    if STATE.draw_handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(STATE.draw_handle, 'WINDOW')
        STATE.draw_handle = None

    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)

    STATE.textures.clear()
