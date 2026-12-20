# 2026 - copyright - all rights reserved - clayton thomas baber

"""ModernGL 3.3 Core batched 2D SDF + polyline + polygon + text-overlay renderer."""
from __future__ import annotations

import math

import moderngl
import numpy as np
import pygame


LOGICAL_W = 1920.0
LOGICAL_H = 1080.0

_SDF_RECT_VERT = """
#version 330 core
in vec2 in_unit;
in vec4 in_rect;    // (x, y, w, h) top-left logical coords
in vec4 in_fill;    // RGBA
in vec4 in_border;  // RGBA
in vec4 in_params;  // (radius, border_w [<0 => dashed], sheen, glow)

uniform vec2 u_logical;

out vec2 v_local;
out vec2 v_half;
out vec4 v_fill;
out vec4 v_border;
out vec4 v_params;

void main() {
  float pad = 2.0 + max(in_params.w, 0.0) * 6.0;
  vec2 half_sz = in_rect.zw * 0.5;
  vec2 center = in_rect.xy + half_sz;
  vec2 local = (in_unit - 0.5) * (in_rect.zw + vec2(pad * 2.0));
  vec2 pos = center + local;
  vec2 ndc = vec2((pos.x / u_logical.x) * 2.0 - 1.0, 1.0 - (pos.y / u_logical.y) * 2.0);
  gl_Position = vec4(ndc, 0.0, 1.0);
  v_local = local;
  v_half = half_sz;
  v_fill = in_fill;
  v_border = in_border;
  v_params = in_params;
}
"""

_SDF_RECT_FRAG = """
#version 330 core
in vec2 v_local;
in vec2 v_half;
in vec4 v_fill;
in vec4 v_border;
in vec4 v_params;

out vec4 f_color;

float sdRoundedBox(vec2 p, vec2 b, float r) {
  float rc = min(r, min(b.x, b.y));
  vec2 q = abs(p) - b + vec2(rc);
  return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - rc;
}

void main() {
  float radius = v_params.x;
  float bw_raw = v_params.y;
  float sheen = v_params.z;
  float glow = v_params.w;

  float d = sdRoundedBox(v_local, v_half, radius);
  float aa = max(fwidth(d), 0.65);

  float outer_a = 1.0 - smoothstep(-aa * 0.5, aa * 0.5, d);
  float bw = abs(bw_raw);
  float inner_a = (bw > 0.01)
      ? (1.0 - smoothstep(-bw - aa * 0.5, -bw + aa * 0.5, d))
      : outer_a;
  float border_mask = clamp(outer_a - inner_a, 0.0, 1.0);

  if (bw_raw < -0.01) {
    float dash = step(0.0, sin((v_local.x + v_local.y) * 0.65));
    border_mask *= dash;
  }

  vec3 fill_rgb = v_fill.rgb;
  if (sheen > 0.001 && inner_a > 0.01) {
    float top_t = clamp((-v_local.y) / max(v_half.y, 1.0), 0.0, 1.0);
    float band = smoothstep(0.18, 0.90, top_t);
    fill_rgb = mix(fill_rgb, vec3(1.0), sheen * band * 0.24);
  }

  vec4 col = vec4(fill_rgb, v_fill.a * inner_a);
  float ba = v_border.a * border_mask;
  vec3 out_rgb = mix(col.rgb, v_border.rgb, clamp(ba / max(col.a + ba, 1e-5), 0.0, 1.0));
  float out_a = clamp(col.a + ba, 0.0, 1.0);

  if (glow > 0.001 && d > 0.0) {
    float ga = exp(-d * 0.42) * glow * 0.55;
    out_rgb = mix(out_rgb, v_border.rgb, clamp(ga / max(out_a + ga, 1e-5), 0.0, 1.0));
    out_a = clamp(out_a + ga, 0.0, 1.0);
  }

  if (out_a < 0.002) discard;
  f_color = vec4(out_rgb, out_a);
}
"""

_FLAT_2D_VERT = """
#version 330 core
in vec2 in_pos;
in vec4 in_color;
uniform vec2 u_logical;
out vec4 v_color;

void main() {
  vec2 ndc = vec2((in_pos.x / u_logical.x) * 2.0 - 1.0, 1.0 - (in_pos.y / u_logical.y) * 2.0);
  gl_Position = vec4(ndc, 0.0, 1.0);
  v_color = in_color;
}
"""

_FLAT_2D_FRAG = """
#version 330 core
in vec4 v_color;
out vec4 f_color;
void main() {
  f_color = v_color;
}
"""

_TEX_QUAD_VERT = """
#version 330 core
in vec2 in_unit;
out vec2 v_uv;
void main() {
  vec2 ndc = vec2(in_unit.x * 2.0 - 1.0, 1.0 - in_unit.y * 2.0);
  gl_Position = vec4(ndc, 0.0, 1.0);
  v_uv = in_unit;
}
"""

_TEX_QUAD_FRAG = """
#version 330 core
in vec2 v_uv;
uniform sampler2D u_tex;
out vec4 f_color;
void main() {
  vec4 c = texture(u_tex, v_uv);
  if (c.a < 0.004) discard;
  f_color = c;
}
"""


class ModernGLCanvas:
  """Instanced ModernGL 3.3 Core renderer operating in 1920x1080 top-left logical coords."""

  def __init__(self, ctx: moderngl.Context, bg_rgba: tuple[float, float, float, float]):
    self.ctx = ctx
    self.bg_rgba = bg_rgba
    self.ctx.enable(moderngl.BLEND)
    self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)

    self._quad_vbo = ctx.buffer(
        np.array(
            [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0],
            dtype=np.float32,
        ).tobytes()
    )

    self._rect_prog = ctx.program(vertex_shader=_SDF_RECT_VERT, fragment_shader=_SDF_RECT_FRAG)
    self._rect_prog["u_logical"].value = (LOGICAL_W, LOGICAL_H)
    self._rect_cap = 2048
    self._rect_vbo = ctx.buffer(reserve=self._rect_cap * 16 * 4, dynamic=True)
    self._rect_vao = self._make_rect_vao()

    self._flat_prog = ctx.program(vertex_shader=_FLAT_2D_VERT, fragment_shader=_FLAT_2D_FRAG)
    self._flat_prog["u_logical"].value = (LOGICAL_W, LOGICAL_H)
    self._tri_cap = 32768
    self._tri_vbo = ctx.buffer(reserve=self._tri_cap * 6 * 4, dynamic=True)
    self._tri_vao = ctx.vertex_array(self._flat_prog, [(self._tri_vbo, "2f 4f", "in_pos", "in_color")])

    self._line_cap = 32768
    self._line_vbo = ctx.buffer(reserve=self._line_cap * 6 * 4, dynamic=True)
    self._line_vao = ctx.vertex_array(self._flat_prog, [(self._line_vbo, "2f 4f", "in_pos", "in_color")])

    self._tex_prog = ctx.program(vertex_shader=_TEX_QUAD_VERT, fragment_shader=_TEX_QUAD_FRAG)
    self._tex_prog["u_tex"].value = 0
    self._tex_vao = ctx.vertex_array(self._tex_prog, [(self._quad_vbo, "2f", "in_unit")])
    self._text_tex = ctx.texture((int(LOGICAL_W), int(LOGICAL_H)), 4)
    self._text_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)

    self._rects: list[tuple[float, ...]] = []
    self._tris: list[float] = []
    self._lines: list[float] = []

  def _make_rect_vao(self):
    return self.ctx.vertex_array(
        self._rect_prog,
        [
            (self._quad_vbo, "2f", "in_unit"),
            (self._rect_vbo, "4f 4f 4f 4f /i", "in_rect", "in_fill", "in_border", "in_params"),
        ],
    )

  def begin_frame(self, win_w: int, win_h: int) -> None:
    self.ctx.viewport = (0, 0, max(1, win_w), max(1, win_h))
    self.ctx.clear(self.bg_rgba[0], self.bg_rgba[1], self.bg_rgba[2], 1.0)
    target_aspect = LOGICAL_W / LOGICAL_H
    cur_aspect = win_w / max(1.0, float(win_h))
    if cur_aspect > target_aspect:
      vp_h = win_h
      vp_w = int(round(win_h * target_aspect))
      vp_x, vp_y = (win_w - vp_w) // 2, 0
    else:
      vp_w = win_w
      vp_h = int(round(win_w / target_aspect))
      vp_x, vp_y = 0, (win_h - vp_h) // 2
    self.ctx.viewport = (vp_x, vp_y, max(1, vp_w), max(1, vp_h))
    self._rects.clear()
    self._tris.clear()
    self._lines.clear()

  def add_rect(
      self, x: float, y: float, w: float, h: float,
      fill: tuple[float, float, float, float],
      border: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
      *, radius: float = 0.0, border_w: float = 0.0, sheen: float = 0.0, glow: float = 0.0,
  ) -> None:
    self._rects.append((
        x, y, w, h,
        fill[0], fill[1], fill[2], fill[3],
        border[0], border[1], border[2], border[3],
        radius, border_w, sheen, glow,
    ))

  def add_line(
      self, x0: float, y0: float, x1: float, y1: float,
      color: tuple[float, float, float, float],
      color1: tuple[float, float, float, float] | None = None,
  ) -> None:
    c1 = color if color1 is None else color1
    self._lines.extend((x0, y0, *color, x1, y1, *c1))

  def add_thick_line(
      self, x0: float, y0: float, x1: float, y1: float, width: float,
      color: tuple[float, float, float, float],
      color1: tuple[float, float, float, float] | None = None,
  ) -> None:
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy)
    if length < 1e-4:
      return
    nx, ny = -dy / length * (width * 0.5), dx / length * (width * 0.5)
    c1 = color if color1 is None else color1
    ax, ay, bx, by = x0 + nx, y0 + ny, x0 - nx, y0 - ny
    cx, cy, dx2, dy2 = x1 - nx, y1 - ny, x1 + nx, y1 + ny
    self._tris.extend((
        ax, ay, *color, bx, by, *color, cx, cy, *c1,
        ax, ay, *color, cx, cy, *c1, dx2, dy2, *c1,
    ))

  def add_dashed_line(
      self, x0: float, y0: float, x1: float, y1: float,
      color: tuple[float, float, float, float],
      dash: float = 8.0, gap: float = 6.0, width: float = 1.2,
  ) -> None:
    length = math.hypot(x1 - x0, y1 - y0)
    if length < 1.0:
      return
    step, ux, uy = dash + gap, (x1 - x0) / length, (y1 - y0) / length
    pos = 0.0
    while pos < length:
      end = min(length, pos + dash)
      self.add_thick_line(x0 + ux * pos, y0 + uy * pos, x0 + ux * end, y0 + uy * end, width, color)
      pos += step

  def add_quad_tris(
      self, x0: float, y0: float, x1: float, y1: float,
      x2: float, y2: float, x3: float, y3: float,
      color: tuple[float, float, float, float],
  ) -> None:
    self._tris.extend((
        x0, y0, *color, x1, y1, *color, x2, y2, *color,
        x0, y0, *color, x2, y2, *color, x3, y3, *color,
    ))

  def flush_rects(self) -> None:
    if not self._rects:
      return
    arr = np.asarray(self._rects, dtype=np.float32)
    n = arr.shape[0]
    if n > self._rect_cap:
      self._rect_cap = max(n, self._rect_cap * 2)
      self._rect_vbo.release()
      self._rect_vao.release()
      self._rect_vbo = self.ctx.buffer(reserve=self._rect_cap * 16 * 4, dynamic=True)
      self._rect_vao = self._make_rect_vao()
    self._rect_vbo.write(arr.tobytes())
    self._rect_vao.render(moderngl.TRIANGLES, instances=n)
    self._rects.clear()

  def flush_lines(self) -> None:
    if not self._lines:
      return
    arr = np.asarray(self._lines, dtype=np.float32)
    n_verts = arr.size // 6
    if n_verts > self._line_cap:
      self._line_cap = max(n_verts, self._line_cap * 2)
      self._line_vbo.release()
      self._line_vao.release()
      self._line_vbo = self.ctx.buffer(reserve=self._line_cap * 6 * 4, dynamic=True)
      self._line_vao = self.ctx.vertex_array(self._flat_prog, [(self._line_vbo, "2f 4f", "in_pos", "in_color")])
    self._line_vbo.write(arr.tobytes())
    self._line_vao.render(moderngl.LINES, vertices=n_verts)
    self._lines.clear()

  def flush_tris(self) -> None:
    if not self._tris:
      return
    arr = np.asarray(self._tris, dtype=np.float32)
    n_verts = arr.size // 6
    if n_verts > self._tri_cap:
      self._tri_cap = max(n_verts, self._tri_cap * 2)
      self._tri_vbo.release()
      self._tri_vao.release()
      self._tri_vbo = self.ctx.buffer(reserve=self._tri_cap * 6 * 4, dynamic=True)
      self._tri_vao = self.ctx.vertex_array(self._flat_prog, [(self._tri_vbo, "2f 4f", "in_pos", "in_color")])
    self._tri_vbo.write(arr.tobytes())
    self._tri_vao.render(moderngl.TRIANGLES, vertices=n_verts)
    self._tris.clear()

  def upload_text_surface(self, surf: pygame.Surface) -> None:
    raw = pygame.image.tobytes(surf, "RGBA", False) if hasattr(pygame.image, "tobytes") else pygame.image.tostring(surf, "RGBA", False)
    self._text_tex.write(raw)

  def draw_text_overlay(self) -> None:
    self._text_tex.use(location=0)
    self._tex_vao.render(moderngl.TRIANGLES)