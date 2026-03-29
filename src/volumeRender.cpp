/* Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *  * Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *  * Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *  * Neither the name of NVIDIA CORPORATION nor the names of its
 *    contributors may be used to endorse or promote products derived
 *    from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
 * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 * PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 * OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

 /*
   Volume rendering sample

   This sample loads a 3D volume from disk and displays it using
   ray marching and 3D textures.

   Note - this is intended to be an example of using 3D textures
   in CUDA, not an optimized volume renderer.

   Changes
   sgg 22/3/2010
   - updated to use texture for display instead of glDrawPixels.
   - changed to render from front-to-back rather than back-to-front.
 */

 // OpenGL Graphics includes
#include <helper_gl.h>
#if defined(__APPLE__) || defined(MACOSX)
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <GLUT/glut.h>
#ifndef glutCloseFunc
#define glutCloseFunc glutWMCloseFunc
#endif
#else
#include <GL/freeglut.h>
#endif

// CUDA Runtime, Interop, and includes
#include <cuda_gl_interop.h>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include <driver_functions.h>
#include <vector_functions.h>
#include <vector_types.h>

// CUDA utilities
#include <helper_cuda.h>

// Helper functions
#include <helper_cuda.h>
#include <helper_functions.h>
#include <helper_timer.h>

#include "glm/glm.hpp"
#include "glm/gtc/matrix_transform.hpp"
#include "glm/gtc/type_ptr.hpp"
#include "LoadShaders.h"
#include "volumeData.h"

#define MAX_EPSILON_ERROR 5.00f
#define THRESHOLD         0.30f

const char* sSDKsample = "CUDA 3D Volume Render";
;
cudaExtent            volumeSize = make_cudaExtent(32, 32, 32);
typedef unsigned char VolumeType;

VolumeDataHost volumeDataHandle;
VolumeDataCommon volumeData;
UIParams params;

uint width = 512, height = 512;
dim3 blockSize(16, 16);
dim3 gridSize;

glm::vec3 viewRotation = glm::vec3(0.f, 0.f, 0.f);
glm::vec3 viewTranslation = glm::vec3(0.0f, 0.0f, -3.0f);
float  invViewMatrix[12];

bool  linearFiltering = true;

GLuint                       pbo = 0;           // OpenGL pixel buffer object
GLuint                       tex = 0;           // OpenGL texture object
struct cudaGraphicsResource* cuda_pbo_resource; // CUDA Graphics Resource (to transfer PBO)

StopWatchInterface* timer = 0;

// Auto-Verification Code
const int    frameCheckNumber = 2;
int          fpsCount = 0; // FPS count for averaging
int          fpsLimit = 1; // FPS limit for sampling
int          g_Index = 0;
unsigned int frameCount = 0;

// OpenGL Shader Variables
GLuint  h_shaderProgramQuad;
GLuint  emptyVAO;
GLint   loc_inputTexture;

int* pArgc;
char** pArgv;

#ifndef MAX
#define MAX(a, b) ((a > b) ? a : b)
#endif

enum MenuOptions {
    ENGINE = 1,
    BIG_HEAD,
    BRAIN,
    EXIT
};

void initPixelBuffer();

void prepareShaders()
{
    ShaderInfo shaderInfoQuad[3] = {
        {GL_VERTEX_SHADER, "../shaders/quad.vert" },
        {GL_FRAGMENT_SHADER, "../shaders/quad.frag" },
        {GL_NONE, nullptr}
    };
    h_shaderProgramQuad = LoadShaders(shaderInfoQuad);

    glUseProgram(h_shaderProgramQuad);
    loc_inputTexture = glGetUniformLocation(h_shaderProgramQuad, "u_inputTexture");
    glUseProgram(0);

    glGenVertexArrays(1, &emptyVAO);
}

void menuCallback(int item) {
    switch (item) {
    case ENGINE:
        volumeDataHandle.loadFromFile("../volumeData/engine/engine.json");
        volumeData = volumeDataHandle.getVolumeDataCommon();

        viewTranslation = glm::vec3(0.05f, 0.05f, -3.f);
        viewRotation = glm::vec3(0.f, -180.f, 0.f);

        break;
    case BIG_HEAD:
        volumeDataHandle.loadFromFile("../volumeData/head/bighead_skin.json");
        volumeData = volumeDataHandle.getVolumeDataCommon();

        viewTranslation = glm::vec3(-0.15f, 0.05f, -3.f);
        viewRotation = glm::vec3(75.f, -180.f, 0.f);

        break;
    case BRAIN:
        volumeDataHandle.loadFromFile("../volumeData/brain/brain.json");
        volumeData = volumeDataHandle.getVolumeDataCommon();

        viewTranslation = glm::vec3(-0.15f, 0.05f, -3.f);
        viewRotation = glm::vec3(75.f, -180.f, 0.f);

        break;
    case EXIT:
        exit(0);
        break;
    }

    glutPostRedisplay();
}

void initMenu() {
    int menu = glutCreateMenu(menuCallback);
    glutAddMenuEntry("Engine", ENGINE);
    glutAddMenuEntry("Big Head", BIG_HEAD);
    glutAddMenuEntry("Brain", BRAIN);
    glutAddMenuEntry("Exit", EXIT);

    glutAttachMenu(GLUT_RIGHT_BUTTON);

    // Initial State
    menuCallback(BIG_HEAD);
}

void computeFPS()
{
    frameCount++;
    fpsCount++;

    if (fpsCount == fpsLimit) {
        char  fps[256];
        float ifps = 1.f / (sdkGetAverageTimerValue(&timer) / 1000.f);
        sprintf(fps, "Volume Render: %3.1f fps", ifps);

        glutSetWindowTitle(fps);
        fpsCount = 0;

        fpsLimit = (int)MAX(1.f, ifps);
        sdkResetTimer(&timer);
    }
}

// render image using CUDA
void render()
{
    copyInvViewMatrix(invViewMatrix, sizeof(float4) * 3);

    // map PBO to get CUDA device pointer
    uint* d_output;
    // map PBO to get CUDA device pointer
    checkCudaErrors(cudaGraphicsMapResources(1, &cuda_pbo_resource, 0));
    size_t num_bytes;
    checkCudaErrors(cudaGraphicsResourceGetMappedPointer((void**)&d_output, &num_bytes, cuda_pbo_resource));
    // printf("CUDA mapped PBO: May access %ld bytes\n", num_bytes);

    // clear image
    checkCudaErrors(cudaMemset(d_output, 0, width * height * 4));

    // call CUDA kernel, writing results to PBO
    render_kernel(gridSize, blockSize, d_output, width, height, params, volumeData);

    getLastCudaError("kernel failed");

    checkCudaErrors(cudaGraphicsUnmapResources(1, &cuda_pbo_resource, 0));
}

// display results using OpenGL (called by GLUT)
void display()
{
    if (volumeData.volumeTex == 0) {
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glutSwapBuffers();
        return;
    }

    sdkStartTimer(&timer);

    // use glm to build view matrix
    glm::mat4 invView;
    invView = glm::rotate(glm::mat4(1.f), glm::radians(-viewRotation.x), glm::vec3(1.f, 0.f, 0.f));
    invView = glm::rotate(invView, glm::radians(-viewRotation.y), glm::vec3(0.f, 1.f, 0.f));
    invView = glm::translate(invView, -viewTranslation);

    const float* invViewPtr = glm::value_ptr(invView);
    invViewMatrix[0] = invViewPtr[0];
    invViewMatrix[1] = invViewPtr[4];
    invViewMatrix[2] = invViewPtr[8];
    invViewMatrix[3] = invViewPtr[12];
    invViewMatrix[4] = invViewPtr[1];
    invViewMatrix[5] = invViewPtr[5];
    invViewMatrix[6] = invViewPtr[9];
    invViewMatrix[7] = invViewPtr[13];
    invViewMatrix[8] = invViewPtr[2];
    invViewMatrix[9] = invViewPtr[6];
    invViewMatrix[10] = invViewPtr[10];
    invViewMatrix[11] = invViewPtr[14];

    render();

    // display results
    glClear(GL_COLOR_BUFFER_BIT);

    // draw image from PBO
    glDisable(GL_DEPTH_TEST);

    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
#if 0
    // draw using glDrawPixels (slower)
    glRasterPos2i(0, 0);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
    glDrawPixels(width, height, GL_RGBA, GL_UNSIGNED_BYTE, 0);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
#else
    // draw using texture

    // copy from pbo to texture
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, 0);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);

    // draw textured quad
    glUseProgram(h_shaderProgramQuad);

    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex);
    glUniform1i(loc_inputTexture, 0);

    glBindVertexArray(emptyVAO);

    glDrawArrays(GL_TRIANGLES, 0, 3);

    glBindVertexArray(0);
    glBindTexture(GL_TEXTURE_2D, 0);
    glUseProgram(0);
#endif

    glutSwapBuffers();
    glutReportErrors();

    sdkStopTimer(&timer);

    computeFPS();
}

void idle() { glutPostRedisplay(); }

void keyboard(unsigned char key, int x, int y)
{
    switch (key) {
    case 27:
#if defined(__APPLE__) || defined(MACOSX)
        exit(EXIT_SUCCESS);
#else
        glutDestroyWindow(glutGetWindow());
        return;
#endif
        break;

    case 'f':
        linearFiltering = !linearFiltering;
        volumeDataHandle.setTextureFilterMode(linearFiltering);
        break;

    case '+':
        params.density += 0.1f;
        break;

    case '-':
        params.density -= 0.1f;
        break;

    case ']':
        params.brightness += 0.1f;
        break;

    case '[':
        params.brightness -= 0.1f;
        break;

    case ';':
        params.transferOffset += 0.01f;
        break;

    case '\'':
        params.transferOffset -= 0.01f;
        break;

    case '.':
        params.transferScale += 0.01f;
        break;

    case ',':
        params.transferScale -= 0.01f;
        break;

    case '1':
        params.matWeight1 = 1.f - params.matWeight1;
        break;

    case '2':
        params.matWeight2 = 1.f - params.matWeight2;
        break;

    case 'p':
        printf("viewRotation: %f, %f, %f\n", viewRotation.x, viewRotation.y, viewRotation.z);
        printf("viewTranslation: %f, %f, %f\n", viewTranslation.x, viewTranslation.y, viewTranslation.z);
        break;

    default:
        break;
    }

    printf("density = %.2f, brightness = %.2f, transferOffset = %.2f, transferScale "
        "= %.2f, matWeight1: %.2f, matWeight2: %.2f\n",
        params.density,
        params.brightness,
        params.transferOffset,
        params.transferScale,
        params.matWeight1,
        params.matWeight2);
    glutPostRedisplay();
}

int ox, oy;
int buttonState = 0;

void mouse(int button, int state, int x, int y)
{
    if (state == GLUT_DOWN) {
        buttonState |= 1 << button;
    }
    else if (state == GLUT_UP) {
        buttonState = 0;
    }

    ox = x;
    oy = y;
    glutPostRedisplay();
}

void mouseWheel(int wheel, int dir, int x, int y)
{
    const float speed = 0.1f;
    if (dir > 0) {
        viewTranslation.z += speed;
    }
    else {
        viewTranslation.z -= speed;
    }

    glutPostRedisplay();
}

void motion(int x, int y)
{
    float dx, dy;
    dx = (float)(x - ox);
    dy = (float)(y - oy);

    if (buttonState == 2) {
        // middle = translate
        viewTranslation.x += dx / 100.0f;
        viewTranslation.y -= dy / 100.0f;
    }
    else if (buttonState == 1) {
        // left = rotate
        viewRotation.x += dy / 5.0f;
        viewRotation.y += dx / 5.0f;
    }

    ox = x;
    oy = y;
    glutPostRedisplay();
}

int iDivUp(int a, int b) { return (a % b != 0) ? (a / b + 1) : (a / b); }

void reshape(int w, int h)
{
    width = w;
    height = h;
    initPixelBuffer();

    // calculate new grid size
    gridSize = dim3(iDivUp(width, blockSize.x), iDivUp(height, blockSize.y));

    glViewport(0, 0, w, h);

    glutPostRedisplay();
}

void cleanup()
{
    sdkDeleteTimer(&timer);

    //freeCudaBuffers();

    if (pbo) {
        cudaGraphicsUnregisterResource(cuda_pbo_resource);
        glDeleteBuffers(1, &pbo);
        glDeleteTextures(1, &tex);
    }
    // Calling cudaProfilerStop causes all profile data to be
    // flushed before the application exits
    checkCudaErrors(cudaProfilerStop());
}

void initGL(int* argc, char** argv)
{
    // initialize GLUT callback functions
    glutInit(argc, argv);
    glutInitDisplayMode(GLUT_RGB | GLUT_DOUBLE);
    glutInitWindowSize(width, height);
    glutInitContextVersion(4, 5);
    glutInitContextProfile(GLUT_CORE_PROFILE);
    glutCreateWindow("CUDA volume rendering");

    if (!isGLVersionSupported(4, 5)) {
        printf("Required OpenGL extensions are missing.");
        exit(EXIT_SUCCESS);
    }
}

void initPixelBuffer()
{
    if (pbo) {
        // unregister this buffer object from CUDA C
        checkCudaErrors(cudaGraphicsUnregisterResource(cuda_pbo_resource));

        // delete old buffer
        glDeleteBuffers(1, &pbo);
        glDeleteTextures(1, &tex);
    }

    // create pixel buffer object for display
    glGenBuffers(1, &pbo);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
    glBufferData(GL_PIXEL_UNPACK_BUFFER, width * height * sizeof(GLubyte) * 4, 0, GL_STREAM_DRAW);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);

    // register this buffer object with CUDA
    checkCudaErrors(cudaGraphicsGLRegisterBuffer(&cuda_pbo_resource, pbo, cudaGraphicsMapFlagsWriteDiscard));

    // create texture for display
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glBindTexture(GL_TEXTURE_2D, 0);
}

////////////////////////////////////////////////////////////////////////////////
// Program main
////////////////////////////////////////////////////////////////////////////////
int main(int argc, char** argv)
{
    pArgc = &argc;
    pArgv = argv;

#if defined(__linux__)
    setenv("DISPLAY", ":0", 0);
#endif

    // start logs
    printf("%s Starting...\n\n", sSDKsample);

    // First initialize OpenGL context, so we can properly set the GL for CUDA.
    // This is necessary in order to achieve optimal performance with
    // OpenGL/CUDA interop.
    initGL(&argc, argv);

    findCudaDevice(argc, (const char**)argv);

    sdkCreateTimer(&timer);

    printf("Press '+' and '-' to change density (0.1 increments)\n"
        "      ']' and '[' to change brightness\n"
        "      ';' and ''' to modify transfer function offset\n"
        "      '.' and ',' to modify transfer function scale\n"
        "      '1' and '2' to on/off each material\n"
        "\n");

    // calculate new grid size
    gridSize = dim3(iDivUp(width, blockSize.x), iDivUp(height, blockSize.y));


    // This is the normal rendering path for VolumeRender
    glutDisplayFunc(display);
    glutKeyboardFunc(keyboard);
    glutMouseFunc(mouse);
    glutMouseWheelFunc(mouseWheel);
    glutMotionFunc(motion);
    glutReshapeFunc(reshape);
    glutIdleFunc(idle);

    initMenu();
    initPixelBuffer();
    prepareShaders();

#if defined(__APPLE__) || defined(MACOSX)
    atexit(cleanup);
#else
    glutCloseFunc(cleanup);
#endif

    glutMainLoop();
}
