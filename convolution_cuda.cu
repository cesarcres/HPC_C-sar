//
//  convolution_cuda.cu
//
//  Created by Josep Lluis Lerida on 11/03/15.
//  Modified for CUDA GPU parallelization
//
// This program calculates the convolution for PPM images using CUDA.
// Each GPU thread processes one pixel of the image independently.
// Different block sizes are tested to find the best configuration.

#include <stdio.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>
#include <sys/time.h>

// Structure to store image data
struct imagenppm{
    int altura;
    int ancho;
    char *comentario;
    int maxcolor;
    int P;
    int *R;
    int *G;
    int *B;
};
typedef struct imagenppm* ImagenData;

// Structure to store the kernel matrix
struct structkernel{
    int kernelX;
    int kernelY;
    float *vkern;
};
typedef struct structkernel* kernelData;

// ── CPU helper functions ─────────────────────────────────────────────────────

ImagenData initimage(char* nombre, FILE **fp){
    char c;
    char comentario[300];
    int i=0;
    ImagenData img=NULL;
    if((*fp=fopen(nombre,"r"))==NULL){ perror("Error: "); return NULL; }
    img=(ImagenData)malloc(sizeof(struct imagenppm));
    fscanf(*fp,"%c%d ",&c,&(img->P));
    while((c=fgetc(*fp))!='\n'){comentario[i]=c;i++;}
    comentario[i]='\0';
    img->comentario=calloc(strlen(comentario)+1,sizeof(char));
    strcpy(img->comentario,comentario);
    fscanf(*fp,"%d %d %d",&img->ancho,&img->altura,&img->maxcolor);
    int chunk=img->ancho*img->altura;
    if((img->R=calloc(chunk,sizeof(int)))==NULL){return NULL;}
    if((img->G=calloc(chunk,sizeof(int)))==NULL){return NULL;}
    if((img->B=calloc(chunk,sizeof(int)))==NULL){return NULL;}
    return img;
}

kernelData leerKernel(char* nombre){
    FILE *fp; int i=0; kernelData kern=NULL;
    fp=fopen(nombre,"r");
    if(!fp){ perror("Error: "); return NULL; }
    kern=(kernelData)malloc(sizeof(struct structkernel));
    fscanf(fp,"%d,%d,",&kern->kernelX,&kern->kernelY);
    kern->vkern=(float*)malloc(kern->kernelX*kern->kernelY*sizeof(float));
    for(i=0;i<(kern->kernelX*kern->kernelY)-1;i++) fscanf(fp,"%f,",&kern->vkern[i]);
    fscanf(fp,"%f",&kern->vkern[i]);
    fclose(fp);
    return kern;
}

int initfilestore(ImagenData img, FILE **fp, char* nombre){
    if((*fp=fopen(nombre,"w"))==NULL){perror("Error: ");return -1;}
    fprintf(*fp,"P%d\n%s\n%d %d\n%d\n",img->P,img->comentario,img->ancho,img->altura,img->maxcolor);
    return 0;
}

void freeImagestructure(ImagenData *src){
    free((*src)->comentario);
    free((*src)->R); free((*src)->G); free((*src)->B);
    free(*src);
}

// ── CUDA kernel ──────────────────────────────────────────────────────────────
//
// Each thread computes the convolution for one pixel.
// Thread (x,y) handles pixel at column x, row y.
// Direct index access is used — no pointer arithmetic.
//
__global__ void convolve2D_kernel(int* in, int* out,
                                   int dataSizeX, int dataSizeY,
                                   float* kernel,
                                   int kernelSizeX, int kernelSizeY)
{
    // Calculate which pixel this thread is responsible for
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    // Make sure we don't go outside the image boundaries
    if(col >= dataSizeX || row >= dataSizeY) return;

    int kCenterX = kernelSizeX / 2;
    int kCenterY = kernelSizeY / 2;

    int rowMax = row + kCenterY;
    int rowMin = row - dataSizeY + kCenterY;
    int colMax = col + kCenterX;
    int colMin = col - dataSizeX + kCenterX;

    float sum = 0.0f;

    // Apply the kernel to this pixel
    for(int m = 0; m < kernelSizeY; ++m){
        if(m <= rowMax && m > rowMin){
            for(int n = 0; n < kernelSizeX; ++n){
                if(n <= colMax && n > colMin){
                    sum += in[(row - m + kCenterY) * dataSizeX + (col - n + kCenterX)]
                           * kernel[m * kernelSizeX + n];
                }
            }
        }
    }

    // Store result
    if(sum >= 0) out[row * dataSizeX + col] = (int)(sum + 0.5f);
    else         out[row * dataSizeX + col] = (int)(sum - 0.5f);
}

// ── Helper: run convolution with given block size and measure time ────────────
double runConvolution(int* d_in, int* d_out,
                      int width, int height,
                      float* d_kernel, int kSizeX, int kSizeY,
                      int blockSize)
{
    dim3 block(blockSize, blockSize);
    dim3 grid((width  + blockSize - 1) / blockSize,
              (height + blockSize - 1) / blockSize);

    // Use CUDA events for precise GPU timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    convolve2D_kernel<<<grid, block>>>(d_in, d_out, width, height,
                                       d_kernel, kSizeX, kSizeY);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return (double)ms / 1000.0;
}

// ── MAIN ─────────────────────────────────────────────────────────────────────
int main(int argc, char **argv)
{
    if(argc != 5){
        printf("Usage: %s <image> <kernel> <output> <block_size>\n", argv[0]);
        printf("  block_size: threads per block dimension (e.g. 8, 16, 32)\n");
        return -1;
    }

    int blockSize = atoi(argv[4]);
    struct timeval tim;
    double tstart, tread, tkernel, tupload, tconv, tdownload, tstore, tend;

    // ── Read image ────────────────────────────────────────────────────────────
    gettimeofday(&tim, NULL);
    tstart = tim.tv_sec + (tim.tv_usec / 1000000.0);

    FILE *fpsrc = NULL, *fpdst = NULL;
    ImagenData source = initimage(argv[1], &fpsrc);
    if(!source){ printf("Error reading image\n"); return -1; }

    int total = source->altura * source->ancho;
    for(int i=0; i<total; i++)
        fscanf(fpsrc, "%d %d %d ", &source->R[i], &source->G[i], &source->B[i]);

    gettimeofday(&tim, NULL);
    tread = (tim.tv_sec + (tim.tv_usec / 1000000.0)) - tstart;

    // ── Read kernel ───────────────────────────────────────────────────────────
    gettimeofday(&tim, NULL);
    double kstart = tim.tv_sec + (tim.tv_usec / 1000000.0);

    kernelData kern = leerKernel(argv[2]);
    if(!kern){ printf("Error reading kernel\n"); return -1; }

    gettimeofday(&tim, NULL);
    tkernel = (tim.tv_sec + (tim.tv_usec / 1000000.0)) - kstart;

    // ── Allocate output image ─────────────────────────────────────────────────
    ImagenData output = (ImagenData)malloc(sizeof(struct imagenppm));
    output->P = source->P;
    output->ancho = source->ancho;
    output->altura = source->altura;
    output->maxcolor = source->maxcolor;
    output->comentario = calloc(strlen(source->comentario)+1, sizeof(char));
    strcpy(output->comentario, source->comentario);
    output->R = (int*)calloc(total, sizeof(int));
    output->G = (int*)calloc(total, sizeof(int));
    output->B = (int*)calloc(total, sizeof(int));

    int width  = source->ancho;
    int height = source->altura;
    int kSizeX = kern->kernelX;
    int kSizeY = kern->kernelY;
    int kTotal = kSizeX * kSizeY;

    // ── Upload data to GPU ────────────────────────────────────────────────────
    gettimeofday(&tim, NULL);
    double upstart = tim.tv_sec + (tim.tv_usec / 1000000.0);

    int *d_R, *d_G, *d_B;
    int *d_outR, *d_outG, *d_outB;
    float *d_kernel;

    cudaMalloc((void**)&d_R,      total  * sizeof(int));
    cudaMalloc((void**)&d_G,      total  * sizeof(int));
    cudaMalloc((void**)&d_B,      total  * sizeof(int));
    cudaMalloc((void**)&d_outR,   total  * sizeof(int));
    cudaMalloc((void**)&d_outG,   total  * sizeof(int));
    cudaMalloc((void**)&d_outB,   total  * sizeof(int));
    cudaMalloc((void**)&d_kernel, kTotal * sizeof(float));

    // Copy data from CPU to GPU
    cudaMemcpy(d_R,      source->R,    total  * sizeof(int),   cudaMemcpyHostToDevice);
    cudaMemcpy(d_G,      source->G,    total  * sizeof(int),   cudaMemcpyHostToDevice);
    cudaMemcpy(d_B,      source->B,    total  * sizeof(int),   cudaMemcpyHostToDevice);
    cudaMemcpy(d_kernel, kern->vkern,  kTotal * sizeof(float), cudaMemcpyHostToDevice);

    gettimeofday(&tim, NULL);
    tupload = (tim.tv_sec + (tim.tv_usec / 1000000.0)) - upstart;

    // ── Run convolution on GPU ────────────────────────────────────────────────
    double tR = runConvolution(d_R, d_outR, width, height, d_kernel, kSizeX, kSizeY, blockSize);
    double tG = runConvolution(d_G, d_outG, width, height, d_kernel, kSizeX, kSizeY, blockSize);
    double tB = runConvolution(d_B, d_outB, width, height, d_kernel, kSizeX, kSizeY, blockSize);
    tconv = tR + tG + tB;

    // ── Download results from GPU ─────────────────────────────────────────────
    gettimeofday(&tim, NULL);
    double dlstart = tim.tv_sec + (tim.tv_usec / 1000000.0);

    cudaMemcpy(output->R, d_outR, total * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(output->G, d_outG, total * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(output->B, d_outB, total * sizeof(int), cudaMemcpyDeviceToHost);

    gettimeofday(&tim, NULL);
    tdownload = (tim.tv_sec + (tim.tv_usec / 1000000.0)) - dlstart;

    // ── Save output image ─────────────────────────────────────────────────────
    gettimeofday(&tim, NULL);
    double sstart = tim.tv_sec + (tim.tv_usec / 1000000.0);

    initfilestore(output, &fpdst, argv[3]);
    int i;
    for(i=0; i<total; i++)
        fprintf(fpdst,"%d %d %d ",output->R[i],output->G[i],output->B[i]);
    fclose(fpdst);
    fclose(fpsrc);

    gettimeofday(&tim, NULL);
    tstore = (tim.tv_sec + (tim.tv_usec / 1000000.0)) - sstart;

    gettimeofday(&tim, NULL);
    tend = tim.tv_sec + (tim.tv_usec / 1000000.0);

    // ── Print results ─────────────────────────────────────────────────────────
    printf("Imatge: %s\n", argv[1]);
    printf("ISizeX : %d\n", width);
    printf("ISizeY : %d\n", height);
    printf("kSizeX : %d\n", kSizeX);
    printf("kSizeY : %d\n", kSizeY);
    printf("Block size: %dx%d\n", blockSize, blockSize);
    printf("%.6lf seconds elapsed for Reading image file.\n", tread);
    printf("%.6lf seconds elapsed for Reading kernel matrix.\n", tkernel);
    printf("%.6lf seconds elapsed for uploading data to GPU.\n", tupload);
    printf("%.6lf seconds elapsed for make the convolution.\n", tconv);
    printf("%.6lf seconds elapsed for downloading results from GPU.\n", tdownload);
    printf("%.6lf seconds elapsed for writing the resulting image.\n", tstore);
    printf("%.6lf seconds elapsed\n", tend - tstart);

    // ── Free GPU memory ───────────────────────────────────────────────────────
    cudaFree(d_R); cudaFree(d_G); cudaFree(d_B);
    cudaFree(d_outR); cudaFree(d_outG); cudaFree(d_outB);
    cudaFree(d_kernel);

    freeImagestructure(&source);
    freeImagestructure(&output);

    return 0;
}
