//
//  convolution_hybrid_dynamic.c
//
//  Created by Josep Lluis Lerida on 11/03/15.
//  Modified for Hybrid MPI+OpenMP parallelization (Dynamic mapping)
//
// Dynamic mapping: process 0 acts as master and distributes row chunks
// to worker processes on demand. Workers ask for work, process it with
// OpenMP, and ask for more until there is nothing left.
// Special case: if only 1 MPI process, process 0 does the convolution directly.

#include <stdio.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdlib.h>
#include <sys/time.h>
#include <omp.h>
#include <mpi.h>

#define TAG_WORK  1
#define TAG_DONE  2
#define TAG_STOP  3
#define CHUNK_ROWS 50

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

struct structkernel{
    int kernelX;
    int kernelY;
    float *vkern;
};
typedef struct structkernel* kernelData;

ImagenData initimage(char* nombre, FILE **fp, int partitions, int halo);
ImagenData duplicateImageData(ImagenData src, int partitions, int halo);
int readImage(ImagenData Img, FILE **fp, int dim, int halosize, long int *position);
int duplicateImageChunk(ImagenData src, ImagenData dst, int dim);
int initfilestore(ImagenData img, FILE **fp, char* nombre, long *position);
int savingChunk(ImagenData img, FILE **fp, int dim, int offset);
int convolve2D(int* inbuf, int* outbuf, int sizeX, int sizeY, float* kernel, int ksizeX, int ksizeY);
void freeImagestructure(ImagenData *src);

ImagenData initimage(char* nombre, FILE **fp, int partitions, int halo){
    char c;
    char comentario[300];
    int i=0, chunk=0;
    ImagenData img=NULL;
    if((*fp=fopen(nombre,"r"))==NULL){ perror("Error: "); }
    else{
        img=(ImagenData)malloc(sizeof(struct imagenppm));
        fscanf(*fp,"%c%d ",&c,&(img->P));
        while((c=fgetc(*fp))!='\n'){comentario[i]=c;i++;}
        comentario[i]='\0';
        img->comentario=calloc(strlen(comentario),sizeof(char));
        strcpy(img->comentario,comentario);
        fscanf(*fp,"%d %d %d",&img->ancho,&img->altura,&img->maxcolor);
        chunk=img->ancho*img->altura/partitions+img->ancho*halo;
        if((img->R=calloc(chunk,sizeof(int)))==NULL){return NULL;}
        if((img->G=calloc(chunk,sizeof(int)))==NULL){return NULL;}
        if((img->B=calloc(chunk,sizeof(int)))==NULL){return NULL;}
    }
    return img;
}

ImagenData duplicateImageData(ImagenData src, int partitions, int halo){
    int chunk=0;
    ImagenData dst=(ImagenData)malloc(sizeof(struct imagenppm));
    dst->P=src->P;
    dst->comentario=calloc(strlen(src->comentario),sizeof(char));
    strcpy(dst->comentario,src->comentario);
    dst->ancho=src->ancho; dst->altura=src->altura; dst->maxcolor=src->maxcolor;
    chunk=dst->ancho*dst->altura/partitions+src->ancho*halo;
    if((dst->R=calloc(chunk,sizeof(int)))==NULL){return NULL;}
    if((dst->G=calloc(chunk,sizeof(int)))==NULL){return NULL;}
    if((dst->B=calloc(chunk,sizeof(int)))==NULL){return NULL;}
    return dst;
}

int readImage(ImagenData img, FILE **fp, int dim, int halosize, long *position){
    int i=0,k=0,haloposition=0;
    if(fseek(*fp,*position,SEEK_SET)) perror("Error: ");
    haloposition=dim-(img->ancho*halosize*2);
    for(i=0;i<dim;i++){
        if(halosize!=0&&i==haloposition)*position=ftell(*fp);
        fscanf(*fp,"%d %d %d ",&img->R[i],&img->G[i],&img->B[i]);
        k++;
    }
    return 0;
}

int duplicateImageChunk(ImagenData src, ImagenData dst, int dim){
    int i=0;
    for(i=0;i<dim;i++){dst->R[i]=src->R[i];dst->G[i]=src->G[i];dst->B[i]=src->B[i];}
    return 0;
}

kernelData leerKernel(char* nombre){
    FILE *fp; int i=0; kernelData kern=NULL;
    fp=fopen(nombre,"r");
    if(!fp){ perror("Error: "); }
    else{
        kern=(kernelData)malloc(sizeof(struct structkernel));
        fscanf(fp,"%d,%d,",&kern->kernelX,&kern->kernelY);
        kern->vkern=(float*)malloc(kern->kernelX*kern->kernelY*sizeof(float));
        for(i=0;i<(kern->kernelX*kern->kernelY)-1;i++) fscanf(fp,"%f,",&kern->vkern[i]);
        fscanf(fp,"%f",&kern->vkern[i]);
        fclose(fp);
    }
    return kern;
}

int initfilestore(ImagenData img, FILE **fp, char* nombre, long *position){
    if((*fp=fopen(nombre,"w"))==NULL){perror("Error: ");return -1;}
    fprintf(*fp,"P%d\n%s\n%d %d\n%d\n",img->P,img->comentario,img->ancho,img->altura,img->maxcolor);
    *position=ftell(*fp);
    return 0;
}

int savingChunk(ImagenData img, FILE **fp, int dim, int offset){
    int i;
    for(i=offset;i<dim+offset;i++) fprintf(*fp,"%d %d %d ",img->R[i],img->G[i],img->B[i]);
    return 0;
}

void freeImagestructure(ImagenData *src){
    free((*src)->comentario); free((*src)->R); free((*src)->G); free((*src)->B); free(*src);
}

// 2D convolution parallelized with OpenMP
// Each process calls this on its assigned chunk of rows
int convolve2D(int* in, int* out, int dataSizeX, int dataSizeY,
               float* kernel, int kernelSizeX, int kernelSizeY)
{
    int i, j, m, n, kCenterX, kCenterY, rowMin, rowMax, colMin, colMax;
    float sum;
    if(!in||!out||!kernel) return -1;
    if(dataSizeX<=0||kernelSizeX<=0) return -1;
    kCenterX=kernelSizeX/2;
    kCenterY=kernelSizeY/2;

    #pragma omp parallel for private(j,m,n,sum,rowMax,rowMin,colMax,colMin)
    for(i=0;i<dataSizeY;++i){
        rowMax=i+kCenterY; rowMin=i-dataSizeY+kCenterY;
        for(j=0;j<dataSizeX;++j){
            colMax=j+kCenterX; colMin=j-dataSizeX+kCenterX;
            sum=0;
            for(m=0;m<kernelSizeY;++m){
                if(m<=rowMax&&m>rowMin){
                    for(n=0;n<kernelSizeX;++n){
                        if(n<=colMax&&n>colMin)
                            sum+=in[(i-m+kCenterY)*dataSizeX+(j-n+kCenterX)]*kernel[m*kernelSizeX+n];
                    }
                }
            }
            if(sum>=0) out[i*dataSizeX+j]=(int)(sum+0.5f);
            else out[i*dataSizeX+j]=(int)(sum-0.5f);
        }
    }
    return 0;
}

//////////////////////////////////////////////////////////////////////////////////////////////////
// MAIN FUNCTION - Hybrid MPI+OpenMP Dynamic mapping
//////////////////////////////////////////////////////////////////////////////////////////////////
int main(int argc, char **argv)
{
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if(argc != 5){
        if(rank==0) printf("Usage: %s <image> <kernel> <output> <partitions>\n", argv[0]);
        MPI_Finalize();
        return -1;
    }

    // All processes read the kernel (it is small)
    kernelData kern = leerKernel(argv[2]);
    if(!kern){ MPI_Finalize(); return -1; }

    // Broadcast kernel to all processes
    MPI_Bcast(&kern->kernelX, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&kern->kernelY, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if(rank != 0)
        kern->vkern = (float*)malloc(kern->kernelX * kern->kernelY * sizeof(float));
    MPI_Bcast(kern->vkern, kern->kernelX*kern->kernelY, MPI_FLOAT, 0, MPI_COMM_WORLD);

    int ancho=0, altura=0;
    ImagenData source=NULL, output=NULL;
    FILE *fpsrc=NULL, *fpdst=NULL;
    long position=0;
    double tstart=0, tend=0, tread=0, tcopy=0, tconv=0, tstore=0;
    double start;
    struct timeval tim;

    if(rank == 0){
        // Master reads the full image
        gettimeofday(&tim,NULL);
        tstart = tim.tv_sec+(tim.tv_usec/1000000.0);
        start  = tstart;
        source = initimage(argv[1], &fpsrc, 1, 0);
        int totalPixels = source->altura * source->ancho;
        readImage(source, &fpsrc, totalPixels, 0, &position);
        gettimeofday(&tim,NULL);
        tread = (tim.tv_sec+(tim.tv_usec/1000000.0)) - start;

        output = duplicateImageData(source, 1, 0);
        duplicateImageChunk(source, output, totalPixels);

        ancho  = source->ancho;
        altura = source->altura;
    }

    // Broadcast image dimensions
    MPI_Bcast(&ancho,  1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&altura, 1, MPI_INT, 0, MPI_COMM_WORLD);

    int chunkRows   = CHUNK_ROWS;
    int chunkPixels = chunkRows * ancho;

    if(rank == 0 && size == 1) {
        //////////////////////////////////////////////////////////////////
        // SPECIAL CASE: only 1 MPI process, do convolution directly
        // No workers available, process 0 does everything itself
        //////////////////////////////////////////////////////////////////
        start = MPI_Wtime();
        convolve2D(source->R, output->R, ancho, altura, kern->vkern, kern->kernelX, kern->kernelY);
        convolve2D(source->G, output->G, ancho, altura, kern->vkern, kern->kernelX, kern->kernelY);
        convolve2D(source->B, output->B, ancho, altura, kern->vkern, kern->kernelX, kern->kernelY);
        tconv = MPI_Wtime() - start;

        // Save result
        gettimeofday(&tim,NULL);
        start = tim.tv_sec+(tim.tv_usec/1000000.0);
        initfilestore(output, &fpdst, argv[3], &position);
        savingChunk(output, &fpdst, altura*ancho, 0);
        fclose(fpdst);
        fclose(fpsrc);
        gettimeofday(&tim,NULL);
        tstore = (tim.tv_sec+(tim.tv_usec/1000000.0)) - start;

        gettimeofday(&tim,NULL);
        tend = tim.tv_sec+(tim.tv_usec/1000000.0);

        printf("Imatge: %s\n", argv[1]);
        printf("ISizeX : %d\n", source->ancho);
        printf("ISizeY : %d\n", source->altura);
        printf("kSizeX : %d\n", kern->kernelX);
        printf("kSizeY : %d\n", kern->kernelY);
        printf("MPI processes  : %d\n", size);
        printf("OMP threads/proc: %d\n", omp_get_max_threads());
        printf("%.6lf seconds elapsed for Reading image file.\n", tread);
        printf("%.6lf seconds elapsed for copying image structure.\n", tcopy);
        printf("%.6lf seconds elapsed for make the convolution.\n", tconv);
        printf("%.6lf seconds elapsed for writing the resulting image.\n", tstore);
        printf("%.6lf seconds elapsed\n", tend-tstart);

        freeImagestructure(&source);
        freeImagestructure(&output);

    } else if(rank == 0) {
        //////////////////////////////////////////////////////////////////
        // MASTER process: distributes chunks dynamically to workers
        //////////////////////////////////////////////////////////////////
        int nextRow = 0;
        int activeWorkers = size - 1;
        MPI_Status status;

        int *recvR = (int*)malloc(chunkPixels * sizeof(int));
        int *recvG = (int*)malloc(chunkPixels * sizeof(int));
        int *recvB = (int*)malloc(chunkPixels * sizeof(int));

        gettimeofday(&tim,NULL);
        start = tim.tv_sec+(tim.tv_usec/1000000.0);

        // Send first chunk to each worker to get them started
        int worker;
        for(worker = 1; worker < size && nextRow < altura; worker++){
            int rows = (nextRow + chunkRows <= altura) ? chunkRows : altura - nextRow;
            int pixels = rows * ancho;
            int header[2] = {nextRow, rows};
            MPI_Send(header, 2, MPI_INT, worker, TAG_WORK, MPI_COMM_WORLD);
            MPI_Send(&source->R[nextRow*ancho], pixels, MPI_INT, worker, TAG_WORK, MPI_COMM_WORLD);
            MPI_Send(&source->G[nextRow*ancho], pixels, MPI_INT, worker, TAG_WORK, MPI_COMM_WORLD);
            MPI_Send(&source->B[nextRow*ancho], pixels, MPI_INT, worker, TAG_WORK, MPI_COMM_WORLD);
            nextRow += rows;
        }

        // Keep sending work as workers finish
        while(activeWorkers > 0){
            int header[2];
            MPI_Recv(header, 2, MPI_INT, MPI_ANY_SOURCE, TAG_DONE, MPI_COMM_WORLD, &status);
            int src    = status.MPI_SOURCE;
            int startR = header[0];
            int numR   = header[1];
            int pixels = numR * ancho;
            MPI_Recv(&output->R[startR*ancho], pixels, MPI_INT, src, TAG_DONE, MPI_COMM_WORLD, &status);
            MPI_Recv(&output->G[startR*ancho], pixels, MPI_INT, src, TAG_DONE, MPI_COMM_WORLD, &status);
            MPI_Recv(&output->B[startR*ancho], pixels, MPI_INT, src, TAG_DONE, MPI_COMM_WORLD, &status);

            if(nextRow < altura){
                int rows = (nextRow + chunkRows <= altura) ? chunkRows : altura - nextRow;
                int newpixels = rows * ancho;
                int newheader[2] = {nextRow, rows};
                MPI_Send(newheader, 2, MPI_INT, src, TAG_WORK, MPI_COMM_WORLD);
                MPI_Send(&source->R[nextRow*ancho], newpixels, MPI_INT, src, TAG_WORK, MPI_COMM_WORLD);
                MPI_Send(&source->G[nextRow*ancho], newpixels, MPI_INT, src, TAG_WORK, MPI_COMM_WORLD);
                MPI_Send(&source->B[nextRow*ancho], newpixels, MPI_INT, src, TAG_WORK, MPI_COMM_WORLD);
                nextRow += rows;
            } else {
                int stopheader[2] = {-1, 0};
                MPI_Send(stopheader, 2, MPI_INT, src, TAG_STOP, MPI_COMM_WORLD);
                activeWorkers--;
            }
        }

        tconv = MPI_Wtime() - start;

        free(recvR); free(recvG); free(recvB);

        // Save result
        gettimeofday(&tim,NULL);
        start = tim.tv_sec+(tim.tv_usec/1000000.0);
        initfilestore(output, &fpdst, argv[3], &position);
        savingChunk(output, &fpdst, altura*ancho, 0);
        fclose(fpdst);
        fclose(fpsrc);
        gettimeofday(&tim,NULL);
        tstore = (tim.tv_sec+(tim.tv_usec/1000000.0)) - start;

        gettimeofday(&tim,NULL);
        tend = tim.tv_sec+(tim.tv_usec/1000000.0);

        printf("Imatge: %s\n", argv[1]);
        printf("ISizeX : %d\n", source->ancho);
        printf("ISizeY : %d\n", source->altura);
        printf("kSizeX : %d\n", kern->kernelX);
        printf("kSizeY : %d\n", kern->kernelY);
        printf("MPI processes  : %d\n", size);
        printf("OMP threads/proc: %d\n", omp_get_max_threads());
        printf("%.6lf seconds elapsed for Reading image file.\n", tread);
        printf("%.6lf seconds elapsed for copying image structure.\n", tcopy);
        printf("%.6lf seconds elapsed for make the convolution.\n", tconv);
        printf("%.6lf seconds elapsed for writing the resulting image.\n", tstore);
        printf("%.6lf seconds elapsed\n", tend-tstart);

        freeImagestructure(&source);
        freeImagestructure(&output);

    } else {
        //////////////////////////////////////////////////////////////////
        // WORKER processes: receive chunks, apply convolution, send back
        //////////////////////////////////////////////////////////////////
        int *localR    = (int*)malloc(chunkPixels * sizeof(int));
        int *localG    = (int*)malloc(chunkPixels * sizeof(int));
        int *localB    = (int*)malloc(chunkPixels * sizeof(int));
        int *localOutR = (int*)malloc(chunkPixels * sizeof(int));
        int *localOutG = (int*)malloc(chunkPixels * sizeof(int));
        int *localOutB = (int*)malloc(chunkPixels * sizeof(int));

        MPI_Status status;
        while(1){
            int header[2];
            MPI_Recv(header, 2, MPI_INT, 0, MPI_ANY_TAG, MPI_COMM_WORLD, &status);
            if(status.MPI_TAG == TAG_STOP) break;

            int startRow = header[0];
            int numRows  = header[1];
            int pixels   = numRows * ancho;

            MPI_Recv(localR, pixels, MPI_INT, 0, TAG_WORK, MPI_COMM_WORLD, &status);
            MPI_Recv(localG, pixels, MPI_INT, 0, TAG_WORK, MPI_COMM_WORLD, &status);
            MPI_Recv(localB, pixels, MPI_INT, 0, TAG_WORK, MPI_COMM_WORLD, &status);

            convolve2D(localR, localOutR, ancho, numRows, kern->vkern, kern->kernelX, kern->kernelY);
            convolve2D(localG, localOutG, ancho, numRows, kern->vkern, kern->kernelX, kern->kernelY);
            convolve2D(localB, localOutB, ancho, numRows, kern->vkern, kern->kernelX, kern->kernelY);

            int doneheader[2] = {startRow, numRows};
            MPI_Send(doneheader, 2, MPI_INT, 0, TAG_DONE, MPI_COMM_WORLD);
            MPI_Send(localOutR, pixels, MPI_INT, 0, TAG_DONE, MPI_COMM_WORLD);
            MPI_Send(localOutG, pixels, MPI_INT, 0, TAG_DONE, MPI_COMM_WORLD);
            MPI_Send(localOutB, pixels, MPI_INT, 0, TAG_DONE, MPI_COMM_WORLD);
        }

        free(localR); free(localG); free(localB);
        free(localOutR); free(localOutG); free(localOutB);
    }

    MPI_Finalize();
    return 0;
}