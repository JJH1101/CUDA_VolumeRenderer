#version 450

out vec2 v_texCoords;

void main()
{
	v_texCoords = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
	gl_Position = vec4(v_texCoords * 2.0f - 1.0f, 0.0f, 1.0f);
}