#version 330 core
layout(location = 0) in vec3 aPos;

uniform mat4 uLightSpace;
layout(location = 3) in mat4 aModel;

void main() {
    gl_Position = uLightSpace * aModel * vec4(aPos, 1.0);
}