#version 330 core
in vec3 vWorldPos;
in vec3 vNormal;
in vec2 vUV;
in float vViewDepth;

uniform sampler2D uTexture;
uniform sampler2DArrayShadow uShadowMap;
uniform sampler2D uNormalMap;
uniform samplerCube uEnvMap;

uniform int   uNormalMapping;
uniform float uNormalStrength;
// Glass: reflectivity comes from the albedo alpha (0 = glass, 1 = opaque); see procedural_textures.
uniform int   uReflections;
uniform vec3  uSkyTint;
uniform vec3  uSkyDusk;
uniform float uGlassReflect;
uniform float uGlassF0;
uniform float uGlassShininess;

// Weather: exp2 distance fog, and rain sheen on surfaces facing up.
uniform vec3  uFogColor;
uniform float uFogDensity;
uniform float uWetness;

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

// Cascaded shadow maps: one layer per slice of view depth (see graphics/cascades.py).
#define MAX_CASCADES 4
uniform mat4  uLightSpace[MAX_CASCADES];
uniform float uCascadeFar[MAX_CASCADES];
uniform float uCascadeOffset[MAX_CASCADES];
uniform float uCascadeBias[MAX_CASCADES];
uniform int   uCascadeCount;
uniform float uCascadeBlend;
uniform float uShadowFar;
uniform int   uDebug;

#define MAX_LAMPS 24
uniform vec3  uLampPos[MAX_LAMPS];
uniform int   uLampCount;
uniform float uLampStrength;
const vec3 LAMP_COLOR = vec3(1.0, 0.82, 0.55);

out vec4 FragColor;

float sampleCascade(int i, vec3 worldPos, vec3 N, float sinTheta) {
    vec3 pos = worldPos + N * (uCascadeOffset[i] * sinTheta);
    vec4 lp = uLightSpace[i] * vec4(pos, 1.0);
    vec3 p = (lp.xyz / lp.w) * 0.5 + 0.5;
    if (p.z > 1.0) return 1.0;

    // 3x3 taps, each a hardware 2x2 depth comparison.
    float ref = p.z - uCascadeBias[i];
    float lit = 0.0;
    for (int x = -1; x <= 1; x++) {
        for (int y = -1; y <= 1; y++) {
            lit += texture(uShadowMap, vec4(p.xy + vec2(x, y) * uShadowTexel, float(i), ref));
        }
    }
    return lit / 9.0;
}

float shadowFactor(vec3 worldPos, vec3 N, float NdotL, out int cascade) {
    cascade = uCascadeCount;
    if (vViewDepth >= uShadowFar) return 1.0;
    for (int i = 0; i < uCascadeCount; i++) {
        if (vViewDepth < uCascadeFar[i]) { cascade = i; break; }
    }
    if (cascade >= uCascadeCount) return 1.0;

    float sinTheta = sqrt(max(1.0 - NdotL * NdotL, 0.0));
    float lit = sampleCascade(cascade, worldPos, N, sinTheta);

    // Cross-fade into the next cascade near the end of this slice so the switch leaves no seam.
    float start = cascade == 0 ? 0.0 : uCascadeFar[cascade - 1];
    float fadeFrom = uCascadeFar[cascade] - (uCascadeFar[cascade] - start) * uCascadeBlend;
    if (cascade + 1 < uCascadeCount && vViewDepth > fadeFrom) {
        float t = (vViewDepth - fadeFrom) / (uCascadeFar[cascade] - fadeFrom);
        lit = mix(lit, sampleCascade(cascade + 1, worldPos, N, sinTheta), t);
    }
    return mix(lit, 1.0, smoothstep(uShadowFar * 0.9, uShadowFar, vViewDepth));
}

const vec3 CASCADE_TINT[MAX_CASCADES] = vec3[](
    vec3(1.0, 0.45, 0.45), vec3(0.45, 1.0, 0.45), vec3(0.45, 0.6, 1.0), vec3(1.0, 0.95, 0.4));

// Tangent frame from screen-space derivatives (no tangents in the meshes); keeps N where UVs don't vary.
vec3 perturbNormal(vec3 N, vec3 p, vec2 uv) {
    vec3 dp1 = dFdx(p), dp2 = dFdy(p);
    vec2 duv1 = dFdx(uv), duv2 = dFdy(uv);
    vec3 dp2perp = cross(dp2, N);
    vec3 dp1perp = cross(N, dp1);
    vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float len2 = max(dot(T, T), dot(B, B));
    if (len2 < 1e-24) return N;
    float inv = inversesqrt(len2);
    vec3 t = texture(uNormalMap, uv).xyz * 2.0 - 1.0;
    t.xy *= uNormalStrength;
    vec3 n = normalize(mat3(T * inv, B * inv, N) * t);
    // Never let the map turn the surface away from the viewer's side of the face.
    return dot(n, N) > 0.05 ? n : N;
}

vec3 skyReflection(vec3 R) {
    vec3 sky = texture(uEnvMap, R).rgb * uSkyTint;
    return sky + uSkyDusk * pow(max(1.0 - abs(R.y), 0.0), 2.0);
}

void main() {
    vec4 surface = texture(uTexture, vUV);
    vec3 albedo = surface.rgb;
    float glass = (1.0 - surface.a) * float(uReflections);
    vec3 Ng = normalize(vNormal);
    float wet = uWetness * smoothstep(0.6, 0.9, Ng.y) * (1.0 - glass);
    albedo *= 1.0 - 0.3 * wet;
    vec3 N = uNormalMapping == 1 ? perturbNormal(Ng, vWorldPos, vUV) : Ng;
    vec3 L = normalize(uLightDir);
    vec3 V = normalize(uViewPos - vWorldPos);

    vec3 ambient = uAmbient * albedo;

    // Faces turned away from the sun stay unlit whatever the normal map says.
    float NgdotL = max(dot(Ng, L), 0.0);
    float facing = smoothstep(0.0, 0.08, NgdotL);
    float NdotL = max(dot(N, L), 0.0) * facing;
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
    vec3 specular = uLightColor * (uSpecular + 0.5 * wet) * spec;

    float shadow = 1.0;
    int cascade = uCascadeCount;
    if (uShadowsOn == 1 && NgdotL > 0.0) {
        shadow = mix(1.0, shadowFactor(vWorldPos, Ng, NgdotL, cascade), uShadowStrength);
    }
    vec3 color = ambient + shadow * (diffuse + specular);

    if (glass > 0.001) {
        // Sky mirrored in the pane: some of it head-on, nearly all of it at grazing angles (Schlick).
        float fresnel = uGlassF0 + (1.0 - uGlassF0) * pow(1.0 - max(dot(N, V), 0.0), 5.0);
        color = mix(color, skyReflection(reflect(-V, N)), glass * mix(uGlassReflect, 1.0, fresnel));
        float glint = pow(max(dot(N, normalize(L + V)), 0.0), uGlassShininess) * facing;
        color += uLightColor * (2.0 * glint * shadow * glass);
    }

    if (wet > 0.001) {
        // Wet ground mirrors a little of the sky, much more at grazing angles.
        float fresnel = 0.03 + 0.97 * pow(1.0 - max(dot(N, V), 0.0), 5.0);
        color = mix(color, skyReflection(reflect(-V, N)) * (uAmbient * 1.5 + uLightColor * 0.2),
                    wet * fresnel * 0.6);
    }

    if (uLampStrength > 0.0) {
        vec3 lamp = vec3(0.0);
        float glow = 0.0;
        for (int i = 0; i < uLampCount; i++) {
            vec3 d = uLampPos[i] - vWorldPos;
            float dist = max(length(d), 1e-3);
            vec3 Ld = d / dist;
            if (dist < 0.45 && Ng.y < -0.5) glow = 1.0;
            float cone = smoothstep(0.45, 0.85, Ld.y);
            float att = (1.0 - smoothstep(10.0, 16.0, dist)) / (1.0 + 0.04 * dist * dist);
            lamp += LAMP_COLOR * (max(dot(N, Ld), 0.0) * cone * att);
        }
        color += uLampStrength * 2.2 * lamp * albedo;
        color = mix(color, vec3(1.0, 0.93, 0.75) * 1.4, glow * uLampStrength);
    }

    float fogDist = length(uViewPos - vWorldPos) * uFogDensity;
    color = mix(uFogColor, color, exp(-fogDist * fogDist));

    if (uDebug == 1)      color = vec3(shadow) * (cascade < uCascadeCount ? vec3(1.0) : vec3(1.0, 0.2, 0.2));
    else if (uDebug == 2) color = N * 0.5 + 0.5;
    else if (uDebug == 3) color *= cascade < uCascadeCount ? CASCADE_TINT[cascade] : vec3(0.5);

    FragColor = vec4(color, 1.0);
}
