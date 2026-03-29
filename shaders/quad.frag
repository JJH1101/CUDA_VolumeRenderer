#version 450

in vec2 v_texCoords;

out vec4 o_fragColor;

layout(binding = 0) uniform sampler2D u_inputTexture;

void main()
{
	o_fragColor = texture(u_inputTexture, v_texCoords);
}