"""
Controls:
  W/S = move forward/back
  A/D = strafe
  Q/E = down/up
  Arrow keys = look around
  T = toggle toon/stylized shading
  R = toggle reflections
  P = save screenshot
  Esc = quit
"""

from __future__ import annotations

import math
import time
import numpy as np
import pygame
import moderngl


VERTEX_SHADER = r"""
in vec2 in_vert;
out vec2 v_uv;

void main() {
    v_uv = in_vert * 0.5 + 0.5;
    gl_Position = vec4(in_vert, 0.0, 1.0);
}
"""


FRAGMENT_SHADER = r"""

in vec2 v_uv;
out vec4 fragColor;

uniform vec2  u_resolution;
uniform vec3  u_camPos;
uniform vec3  u_forward;
uniform vec3  u_right;
uniform vec3  u_up;
uniform float u_fov;
uniform int   u_toon;
uniform int   u_reflections;

const float EPS = 0.0001;
const float INF = 1e20;

// Visible point-light marker. This sphere is intentionally visible in the scene.
const vec3  LIGHT_POS = vec3(-2.3, 3.0, 0.9);
const float LIGHT_RADIUS = 0.28;

struct Hit {
    int hit;
    float t;
    vec3 p;
    vec3 n;
    vec3 color;
    float refl;
    float spec;
    float shine;
    int emissive;
};

Hit makeMiss() {
    Hit h;
    h.hit = 0;
    h.t = INF;
    h.p = vec3(0.0);
    h.n = vec3(0.0, 1.0, 0.0);
    h.color = vec3(0.0);
    h.refl = 0.0;
    h.spec = 0.0;
    h.shine = 1.0;
    h.emissive = 0;
    return h;
}

void keepHit(inout Hit h, float t, vec3 p, vec3 n, vec3 color,
             float refl, float spec, float shine, int emissive) {
    if (t > EPS && t < h.t) {
        h.hit = 1;
        h.t = t;
        h.p = p;
        h.n = normalize(n);
        h.color = color;
        h.refl = refl;
        h.spec = spec;
        h.shine = shine;
        h.emissive = emissive;
    }
}

void hitSphere(inout Hit h, vec3 ro, vec3 rd, vec3 c, float r, vec3 color,
               float refl, float spec, float shine, int emissive) {
    vec3 oc = ro - c;
    float b = dot(oc, rd);
    float cc = dot(oc, oc) - r * r;
    float disc = b * b - cc;
    if (disc < 0.0) return;

    float s = sqrt(disc);
    float t = -b - s;
    if (t < EPS) t = -b + s;
    if (t < EPS) return;

    vec3 p = ro + t * rd;
    keepHit(h, t, p, normalize(p - c), color, refl, spec, shine, emissive);
}

void hitPlane(inout Hit h, vec3 ro, vec3 rd) {
    vec3 n = vec3(0.0, 1.0, 0.0);
    float denom = dot(n, rd);
    if (abs(denom) < EPS) return;

    float t = dot(vec3(0.0, -1.0, 0.0) - ro, n) / denom;
    if (t < EPS) return;

    vec3 p = ro + t * rd;
    float checker = mod(floor(p.x) + floor(p.z), 2.0);
    vec3 base = vec3(0.55, 0.58, 0.62);
    vec3 color = mix(base, base * 0.55, checker);

    keepHit(h, t, p, n, color, 0.03, 0.10, 20.0, 0);
}

vec3 pseudoColor(float f) {
    return 0.45 + 0.45 * sin(vec3(0.9, 1.7, 2.4) * f + vec3(0.0, 1.2, 2.1));
}

void sceneObjects(inout Hit h, vec3 ro, vec3 rd) {
    // Visible light source.
    hitSphere(h, ro, rd, LIGHT_POS, LIGHT_RADIUS, vec3(1.0, 0.94, 0.68), 0.0, 0.0, 1.0, 1);

    // Main showcase spheres.
    hitSphere(h, ro, rd, vec3(-1.4, -0.1, 3.0), 0.90, vec3(0.95, 0.22, 0.18), 0.15, 0.25, 70.0, 0);
    hitSphere(h, ro, rd, vec3( 1.2, -0.3, 2.6), 0.70, vec3(0.15, 0.35, 1.00), 0.45, 0.35, 90.0, 0);
    hitSphere(h, ro, rd, vec3( 0.1,  0.35,4.2), 0.65, vec3(1.00, 0.72, 0.18), 0.10, 0.35, 80.0, 0);

    // Extra small spheres make the scene richer while staying simple enough to explain.
    for (int i = 0; i < 32; ++i) {
        float fi = float(i);
        float x = sin(fi * 12.9898) * 4.1;
        float z = 4.7 + mod(fi * 1.21, 5.0);
        float r = 0.12 + 0.10 * fract(sin(fi * 8.123) * 43758.5453);
        vec3 c = vec3(x, -1.0 + r, z);
        hitSphere(h, ro, rd, c, r, pseudoColor(fi), 0.02, 0.12, 30.0, 0);
    }
}

Hit intersectScene(vec3 ro, vec3 rd, bool includePlane) {
    Hit h = makeMiss();
    if (includePlane) hitPlane(h, ro, rd);
    sceneObjects(h, ro, rd);
    return h;
}

bool shadowed(vec3 p, vec3 n, vec3 ldir, float ldist) {
    Hit sh = intersectScene(p + n * EPS * 30.0, ldir, false);

    // The visible light sphere itself should not count as a blocker.
    if (sh.hit == 1 && sh.emissive == 1) return false;

    return (sh.hit == 1 && sh.t < ldist);
}

vec3 sky(vec3 rd) {
    float t = 0.5 * (rd.y + 1.0);
    return mix(vec3(0.68, 0.80, 0.96), vec3(0.08, 0.12, 0.20), t);
}

vec3 shadeBase(vec3 ro, vec3 rd, bool useShadows, out Hit h) {
    h = intersectScene(ro, rd, true);
    if (h.hit == 0) return sky(rd);

    if (h.emissive == 1) {
        return vec3(5.0, 4.6, 3.2);
    }

    vec3 lvec = LIGHT_POS - h.p;
    float ldist = length(lvec);
    vec3 ldir = lvec / max(ldist, EPS);
    vec3 view = normalize(ro - h.p);

    float diff = max(0.0, dot(h.n, ldir));
    bool sh = false;
    if (useShadows) sh = shadowed(h.p, h.n, ldir, ldist);
    if (sh) diff *= 0.18;

    float ambient = 0.12;
    vec3 col;

    if (u_toon == 1) {
        float q;
        if (diff < 0.25) q = 0.18;
        else if (diff < 0.55) q = 0.45;
        else if (diff < 0.80) q = 0.72;
        else q = 1.00;

        float rim = (dot(view, h.n) < 0.35) ? 0.18 : 0.0;
        col = h.color * (ambient + q) + rim * vec3(0.08, 0.10, 0.12);
    } else {
        vec3 halfv = normalize(ldir + view);
        float spec = pow(max(0.0, dot(h.n, halfv)), h.shine) * h.spec;
        if (sh) spec *= 0.08;
        col = h.color * (ambient + 0.92 * diff) + spec * vec3(1.0);
    }

    return clamp(col, 0.0, 1.0);
}

void main() {
    vec2 p = v_uv * 2.0 - 1.0;
    p.x *= u_resolution.x / u_resolution.y;

    float scale = tan(radians(u_fov) * 0.5);
    vec3 rd = normalize(u_forward + p.x * scale * u_right + p.y * scale * u_up);

    Hit h;
    vec3 col = shadeBase(u_camPos, rd, true, h);

    if (u_reflections == 1 && h.hit == 1 && h.refl > 0.01 && h.emissive == 0) {
        vec3 rr = normalize(reflect(rd, h.n));
        Hit rh;
        vec3 rc = shadeBase(h.p + h.n * EPS * 30.0, rr, false, rh);
        col = mix(col, rc, h.refl);
    }

    // Simple bloom-like boost near the visible light direction.
    vec3 toLight = normalize(LIGHT_POS - u_camPos);
    float glow = pow(max(0.0, dot(rd, toLight)), 180.0) * 0.55;
    col += glow * vec3(1.0, 0.86, 0.45);

    // Gamma correction.
    col = sqrt(clamp(col, 0.0, 1.0));
    fragColor = vec4(col, 1.0);
}
"""


def normalize(v):
    n = np.linalg.norm(v)
    return v if n < 1e-12 else v / n


def camera_basis(yaw, pitch):
    forward = normalize(np.array([
        math.sin(yaw) * math.cos(pitch),
        math.sin(pitch),
        math.cos(yaw) * math.cos(pitch),
    ], dtype=np.float32))
    right = normalize(np.array([math.cos(yaw), 0.0, -math.sin(yaw)], dtype=np.float32))
    up = normalize(np.cross(right, forward)).astype(np.float32)
    return forward.astype(np.float32), right.astype(np.float32), up.astype(np.float32)


def main():
    pygame.init()
    width, height = 1280, 720
    pygame.display.set_mode((width, height), pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE)
    pygame.display.set_caption("Interactive Ray Tracer — No BVH, Visible Light")

    ctx = moderngl.create_context()
    ctx.disable(moderngl.DEPTH_TEST)

    program = ctx.program(vertex_shader=VERTEX_SHADER, fragment_shader=FRAGMENT_SHADER)

    def set_uniform(name, value):
        try:
            program[name].value = value
        except KeyError:
            pass

    vertices = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype="f4")
    vbo = ctx.buffer(vertices.tobytes())
    vao = ctx.simple_vertex_array(program, vbo, "in_vert")

    cam_pos = np.array([0.0, 0.35, -3.2], dtype=np.float32)
    yaw = 0.0
    pitch = 0.0
    toon = False
    reflections = True
    fov = 62.0

    clock = pygame.time.Clock()
    running = True

    while running:
        dt = clock.tick(90) / 1000.0
        dt = min(dt, 0.05)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.VIDEORESIZE:
                width, height = max(320, event.w), max(180, event.h)
                pygame.display.set_mode((width, height), pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE)
                ctx.viewport = (0, 0, width, height)
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_t:
                    toon = not toon
                elif event.key == pygame.K_r:
                    reflections = not reflections
                elif event.key == pygame.K_p:
                    pygame.image.save(pygame.display.get_surface(), f"raytracer_screenshot_{int(time.time())}.png")
                    print("saved screenshot")

        keys = pygame.key.get_pressed()
        forward, right, up = camera_basis(yaw, pitch)
        flat_forward = normalize(np.array([forward[0], 0.0, forward[2]], dtype=np.float32))

        move = np.zeros(3, dtype=np.float32)
        if keys[pygame.K_w]: move += flat_forward
        if keys[pygame.K_s]: move -= flat_forward
        if keys[pygame.K_d]: move += right
        if keys[pygame.K_a]: move -= right
        if keys[pygame.K_e]: move += np.array([0, 1, 0], dtype=np.float32)
        if keys[pygame.K_q]: move -= np.array([0, 1, 0], dtype=np.float32)
        if np.linalg.norm(move) > 1e-6:
            cam_pos += normalize(move) * (2.8 * dt)

        look_speed = 0.3
        if keys[pygame.K_LEFT]: yaw -= look_speed * dt
        if keys[pygame.K_RIGHT]: yaw += look_speed * dt
        if keys[pygame.K_UP]: pitch = min(0.9, pitch + look_speed * 0.75 * dt)
        if keys[pygame.K_DOWN]: pitch = max(-0.9, pitch - look_speed * 0.75 * dt)

        forward, right, up = camera_basis(yaw, pitch)

        ctx.clear(0.0, 0.0, 0.0)
        set_uniform("u_resolution", (float(width), float(height)))
        set_uniform("u_camPos", tuple(float(x) for x in cam_pos))
        set_uniform("u_forward", tuple(float(x) for x in forward))
        set_uniform("u_right", tuple(float(x) for x in right))
        set_uniform("u_up", tuple(float(x) for x in up))
        set_uniform("u_fov", float(fov))
        set_uniform("u_toon", 1 if toon else 0)
        set_uniform("u_reflections", 1 if reflections else 0)

        vao.render(moderngl.TRIANGLE_STRIP)
        pygame.display.flip()

        pygame.display.set_caption(
            f"Interactive Ray Tracer | {clock.get_fps():5.1f} FPS | "
            f"{'TOON' if toon else 'PHONG'} | reflections={reflections}"
        )

    pygame.quit()


if __name__ == "__main__":
    main()