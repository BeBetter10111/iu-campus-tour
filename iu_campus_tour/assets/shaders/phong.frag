#version 330 core
in vec3 vWorldPos;
in vec3 vNormal;
in vec2 vUV;

uniform sampler2D uTexture;
uniform sampler2D uShadowMap;

uniform mat4  uLightSpace;
uniform vec3  uLightDir;
uniform vec3  uLightColor;
uniform vec3  uAmbient;
uniform vec3  uViewPos;
uniform float uSpecular;
uniform float uShininess;
uniform int   uBlinn;
uniform int   uShadowsOn;
uniform float uShadowStrength;    
uniform float uShadowTexel;
uniform float uNormalOffset;
uniform float uBias;
uniform int   uDebug;

#define MAX_LAMPS 24
uniform vec3  uLampPos[MAX_LAMPS];
uniform int   uLampCount;
uniform float uLampStrength;
const vec3 LAMP_COLOR = vec3(1.0, 0.82, 0.55);

out vec4 FragColor;

float shadowFactor(vec3 worldPos, vec3 N, float NdotL, out float coverage) {

    float sinTheta = sqrt(max(1.0 - NdotL * NdotL, 0.0));
    vec3 pos = worldPos + N * (uNormalOffset * sinTheta);

    vec4 lp = uLightSpace * vec4(pos, 1.0);
    vec3 p = (lp.xyz / lp.w) * 0.5 + 0.5;

    vec2 d = abs(p.xy - 0.5) * 2.0;
    float edge = max(d.x, d.y);
    coverage = edge < 1.0 ? 1.0 : 0.0;
    if (p.z > 1.0) return 1.0;

    float lit = 0.0;
    for (int x = -1; x <= 1; x++) {
        for (int y = -1; y <= 1; y++) {
            float closest = texture(uShadowMap, p.xy + vec2(x, y) * uShadowTexel).r;
            lit += (p.z - uBias <= closest) ? 1.0 : 0.0;
        }
    }
    lit /= 9.0;

    return mix(lit, 1.0, smoothstep(0.85, 1.0, edge));
}

void main() {
    vec3 albedo = texture(uTexture, vUV).rgb;
    vec3 N = normalize(vNormal);
    vec3 L = normalize(uLightDir);
    vec3 V = normalize(uViewPos - vWorldPos);

    vec3 ambient = uAmbient * albedo;

    float NdotL = max(dot(N, L), 0.0);
    vec3 diffuse = uLightColor * NdotL * albedo;

    float spec = 0.0;
    if (NdotL > 0.0) {
        if (uBlinn == 1) {
            vec3 H = normalize(L + V);
            spec = pow(max(dot(N, H), 0.0), uShininess * 4.0);
        } else {
            vec3 R = reflect(-L, N);
            spec = pow(max(dot(V, R), 0.0), uShininess);
        }
    }
    vec3 specular = uLightColor * uSpecular * spec;

    float shadow = 1.0;
    float coverage = 1.0;
    if (uShadowsOn == 1 && NdotL > 0.0) {
        shadow = mix(1.0, shadowFactor(vWorldPos, N, NdotL, coverage), uShadowStrength);
    }
    vec3 color = ambient + shadow * (diffuse + specular);

    if (uLampStrength > 0.0) {
        vec3 lamp = vec3(0.0);
        float glow = 0.0;
        for (int i = 0; i < uLampCount; i++) {
            vec3 d = uLampPos[i] - vWorldPos;
            float dist = max(length(d), 1e-3);
            vec3 Ld = d / dist;
            if (dist < 0.45 && N.y < -0.5) glow = 1.0;
            float cone = smoothstep(0.45, 0.85, Ld.y);
            float att = (1.0 - smoothstep(10.0, 16.0, dist)) / (1.0 + 0.04 * dist * dist);
            lamp += LAMP_COLOR * (max(dot(N, Ld), 0.0) * cone * att);
        }
        color += uLampStrength * 2.2 * lamp * albedo;
        color = mix(color, vec3(1.0, 0.93, 0.75) * 1.4, glow * uLampStrength);
    }

    if (uDebug == 1)      color = vec3(shadow) * mix(vec3(1.0, 0.2, 0.2), vec3(1.0), coverage);
    else if (uDebug == 2) color = N * 0.5 + 0.5;

    FragColor = vec4(color, 1.0);
}