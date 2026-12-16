#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUV;

// Per instance (graphics.mesh.InstanceBatch).
layout(location = 3) in mat4 aModel;
layout(location = 7) in mat3 aNormalMatrix;
uniform mat4 uView;
uniform mat4 uProjection;

out vec3 vWorldPos;
out vec3 vNormal;
out vec2 vUV;
out float vViewDepth;

void main() {
    vec4 world = aModel * vec4(aPos, 1.0);
    vWorldPos = world.xyz;                       
    vNormal   = aNormalMatrix * aNormal;         
    vUV       = aUV;
    vec4 eye = uView * world;
    vViewDepth = -eye.z;
    gl_Position = uProjection * eye;
}