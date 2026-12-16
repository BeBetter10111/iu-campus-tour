#version 330 core
in vec3 vDir;
uniform samplerCube uSkybox;
uniform vec3 uSunDir;    
uniform vec3 uSunColor;
uniform float uCloud;      // 0..1 overcast
uniform vec3 uFogColor;
uniform float uFogAmount;  // 0..1 haze over the horizon
uniform float uFlash;      // lightning
out vec4 FragColor;

void main() {
    vec3 dir = normalize(vDir);
    vec3 sky = texture(uSkybox, dir).rgb;

    float h = normalize(uSunDir).y;
    float day = smoothstep(-0.25, 0.2, h);
    float dusk = (1.0 - smoothstep(0.0, 0.35, abs(h))) * pow(max(1.0 - abs(dir.y), 0.0), 2.0);
    sky = sky * mix(vec3(0.07, 0.09, 0.18), vec3(1.0), day) + vec3(0.60, 0.30, 0.35) * dusk * 0.7;

    float c = max(dot(dir, normalize(uSunDir)), 0.0);
    float moon = smoothstep(0.9993, 0.9997, max(dot(dir, -normalize(uSunDir)), 0.0)) * (1.0 - day);
    float disc = smoothstep(0.9990, 0.9996, c);  
    float glow = pow(c, 48.0) * 0.35;             

    vec3 color = sky + (uSunColor * (disc + glow) + vec3(0.8, 0.85, 0.95) * moon) * (1.0 - uCloud);
    // Overcast: grey out and darken the sky toward the fog colour.
    float grey = dot(color, vec3(0.299, 0.587, 0.114));
    color = mix(color, mix(vec3(grey), uFogColor, 0.6) * 0.85, uCloud);
    float haze = uFogAmount * (1.0 - smoothstep(-0.05, mix(0.15, 0.9, uFogAmount), dir.y));
    color = mix(color, uFogColor, haze);
    FragColor = vec4(color + vec3(0.75, 0.8, 1.0) * uFlash * 0.35, 1.0);
}