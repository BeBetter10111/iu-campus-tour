#version 330 core
uniform vec3 uColor;
uniform float uAlpha;
uniform int uSnow;

in float vFade;
out vec4 FragColor;

void main() {
    float alpha = uAlpha * vFade;
    if (uSnow == 1) {
        // Soft round flake.
        vec2 d = gl_PointCoord * 2.0 - 1.0;
        float r = dot(d, d);
        if (r > 1.0) discard;
        alpha *= 1.0 - r;
    }
    FragColor = vec4(uColor, alpha);
}
