#version 330 core
layout(location = 0) in vec3 aSeed;
layout(location = 1) in vec2 aExtra;   // x: per-drop random, y: 1 for the tail end of a rain streak

uniform mat4 uView;
uniform mat4 uProjection;
uniform vec3 uCamera;
uniform vec3 uBox;
uniform vec3 uVelocity;
uniform float uTime;
uniform float uStreak;
uniform float uPointSize;
uniform int uSnow;

out float vFade;

void main() {
    float speed = 0.8 + 0.4 * aExtra.x;
    vec3 travel = uVelocity * speed * uTime;
    // Wrap every drop into a box centred on the camera, so the weather always surrounds the viewer.
    vec3 local = mod(aSeed * uBox + travel - uCamera + 0.5 * uBox, uBox) - 0.5 * uBox;
    vec3 world = uCamera + local;

    if (uSnow == 1) {
        float t = uTime * (0.6 + 0.5 * aExtra.x) + aExtra.x * 6.2832;
        world.xz += 0.45 * vec2(sin(t), cos(t * 0.8));
    }
    world -= uVelocity * speed * uStreak * aExtra.y;

    // Fade out near the box faces so drops never pop in or out.
    vec3 edge = abs(local) / (0.5 * uBox);
    vFade = 1.0 - smoothstep(0.7, 1.0, max(max(edge.x, edge.z), edge.y));

    vec4 eye = uView * vec4(world, 1.0);
    gl_Position = uProjection * eye;
    gl_PointSize = clamp(uPointSize / max(-eye.z, 0.5), 1.0, 12.0);
}
