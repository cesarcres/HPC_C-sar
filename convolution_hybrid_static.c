//
//  convolution_hybrid_static.c
//
//  Created by Josep Lluis Lerida on 11/03/15.
//  Modified for Hybrid MPI+OpenMP parallelization (Static mapping)
//
// This program calculates the convolution for PPM images using a hybrid
// MPI+OpenMP approach. MPI distributes rows of the image between processes,
// and OpenMP parallelizes the convolution within each process.
// Static mapping: each MPI process gets a fixed chunk of rows at the start.

#include <stdio.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdlib.h>
#include <sys/time.h>
#include <time.h>
#include <omp.h>
#include <mpi.h>

// Structure to store image data (dimensions, colors, comment)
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

// Structure to store the kernel matrix and its dimensions
struct structkernel{
    int kernelX;
    int kernelY;
    float *vkern;
};
typedef struct structkernel* kernelData;

//Functions Definition
ImagenData initimage(char* nombre, FILE **fp, int partitions, int halo);
ImagenData duplicateImageData(ImagenData src, int partitions, int halo);
int readImage(ImagenData Img, FILE **fp, int dim, int halosize, long int *position);
int duplicateImageChunk(ImagenData src, ImagenData dst, int dim);
int initfilestore(ImagenData img, FILE **fp, char* nombre, long *position);
int savingChunk(ImagenData img, FILE **fp, int dim, int offset);
int convolve2D(int* inbuf, int* outbuf, int sizeX, int sizeY, float* kernel, int ksizeX, int ksizeY);
void freeImagestructure(ImagenData *src);

//Open Image file and image struct initialization
ImagenData initimage(char* nombre, FILE **fp,int partitions, int halo){
    char c;
    char comentario[300];
    int i=0,chunk=0;
    ImagenData img=NULL;

    if ((*fp=fopen(nombre,"r"))==NULL){
        perror("Error: ");
    }
    else{
        img=(ImagenData) malloc(sizeof(struct imagenppm));
        fscanf(*fp,"%c%d ",&c,&(img->P));
        while((c=fgetc(*fp))!= '\n'){comentario[i]=c;i++;}
        comentario[i]='\0';
        img->comentario = calloc(strlen(comentario),sizeof(char));
        strcpy(img->comentario,comentario);
        fscanf(*fp,"%d %d %d",&img->ancho,&img->altura,&img->maxcolor);
        chunk = img->ancho*img->altura / partitions;
        chunk = chunk + img->ancho * halo;
        if ((img->R=calloc(chunk,sizeof(int))) == NULL) {return NULL;}
        if ((img->G=calloc(chunk,sizeof(int))) == NULL) {return NULL;}
        if ((img->B=calloc(chunk,sizeof(int))) == NULL) {return NULL;}
    }
    return img;
}

//Duplicate the Image struct for the resulting image
ImagenData duplicateImageData(ImagenData src, int partitions, int halo){
    int i=0, chunk=0;
    ImagenData dst=(ImagenData) malloc(sizeof(struct imagenppm));
    dst->P=src->P;
    dst->comentario = calloc(strlen(src->comentario),sizeof(char));
    strcpy(dst->comentario,src->comentario);
    dst->ancho=src->ancho;
    dst->altura=src->altura;
    dst->maxcolor=src->maxcolor;
    chunk = dst->ancho*dst->altura / partitions;
    chunk = chunk + src->ancho * halo;
    if ((dst->R=calloc(chunk,sizeof(int))) == NULL) {return NULL;}
    if ((dst->G=calloc(chunk,sizeof(int))) == NULL) {return NULL;}
    if ((dst->B=calloc(chunk,sizeof(int))) == NULL) {return NULL;}
    return dst;
}

//Read the corresponding chunk from the source Image
int readImage(ImagenData img, FILE **fp, int dim, int halosize, long *position){
    int i=0, k=0, haloposition=0;
    if (fseek(*fp,*position,SEEK_SET))
        perror("Error: ");
    haloposition = dim-(img->ancho*halosize*2);
    for(i=0;i<dim;i++) {
        if (halosize != 0 && i == haloposition) *position=ftell(*fp);
        fscanf(*fp,"%d %d %d ",&img->R[i],&img->G[i],&img->B[i]);
        k++;
    }
    return 0;
}

//Duplication of the just readed source chunk to the destiny image struct chunk
int duplicateImageChunk(ImagenData src, ImagenData dst, int dim){
    int i=0;
    for(i=0;i<dim;i++){
        dst->R[i] = src->R[i];
        dst->G[i] = src->G[i];
        dst->B[i] = src->B[i];
    }
    return 0;
}

// Open kernel file and reading kernel matrix
kernelData leerKernel(char* nombre){
    FILE *fp;
    int i=0;
    kernelData kern=NULL;
    fp=fopen(nombre,"r");
    if(!fp){
        perror("Error: ");
    }
    else{
        kern=(kernelData) malloc(sizeof(struct structkernel));
        fscanf(fp,"%d,%d,", &kern->kernelX, &kern->kernelY);
        kern->vkern = (float *)malloc(kern->kernelX*kern->kernelY*sizeof(float));
        for (i=0;i<(kern->kernelX*kern->kernelY)-1;i++){
            fscanf(fp,"%f,",&kern->vkern[i]);
        }
        fscanf(fp,"%f",&kern->vkern[i]);
        fclose(fp);
    }
    return kern;
}

// Open the image file with the convolution results
int initfilestore(ImagenData img, FILE **fp, char* nombre, long *position){
    if ( (*fp=fopen(nombre,"w")) == NULL ){
        perror("Error: ");
        return -1;
    }
    fprintf(*fp,"P%d\n%s\n%d %d\n%d\n",img->P,img->comentario,img->ancho,img->altura,img->maxcolor);
    *position = ftell(*fp);
    return 0;
}

// Writing the image partition to the resulting file
int savingChunk(ImagenData img, FILE **fp, int dim, int offset){
    int i,k=0;
    for(i=offset;i<dim+offset;i++){
        fprintf(*fp,"%d %d %d ",img->R[i],img->G[i],img->B[i]);
        k++;
    }
    return 0;
}

// Free the space allocated for the image structure
void freeImagestructure(ImagenData *src){
    free((*src)->comentario);
    free((*src)->R);
    free((*src)->G);
    free((*src)->B);
    free(*src);
}

///////////////////////////////////////////////////////////////////////////////
// 2D convolution - parallelized with OpenMP
//
// Each MPI process calls this function on its own chunk of rows.
// OpenMP parallelizes the row loop within each process using all available threads.
// Direct index access is used instead of pointer arithmetic so threads
// can work independently without conflicts.
///////////////////////////////////////////////////////////////////////////////
int convolve2D(int* in, int* out, int dataSizeX, int dataSizeY,
               float* kernel, int kernelSizeX, int kernelSizeY)
{
    int i, j, m, n;
    int kCenterX, kCenterY;
    int rowMin, rowMax;
    int colMin, colMax;
    float sum;

    if(!in || !out || !kernel) return -1;
    if(dataSizeX <= 0 || kernelSizeX <= 0) return -1;

    kCenterX = kernelSizeX / 2;
    kCenterY = kernelSizeY / 2;

    #pragma omp parallel for private(j, m, n, sum, rowMax, rowMin, colMax, colMin)
    for(i = 0; i < dataSizeY; ++i)
    {
        rowMax = i + kCenterY;
        rowMin = i - dataSizeY + kCenterY;

        for(j = 0; j < dataSizeX; ++j)
        {
            colMax = j + kCenterX;
            colMin = j - dataSizeX + kCenterX;
            sum = 0;

            for(m = 0; m < kernelSizeY; ++m)
            {
                if(m <= rowMax && m > rowMin)
                {
                    for(n = 0; n < kernelSizeX; ++n)
                    {
                        if(n <= colMax && n > colMin)
                            sum += in[(i - m + kCenterY) * dataSizeX + (j - n + kCenterX)] * kernel[m * kernelSizeX + n];
                    }
                }
            }

            if(sum >= 0) out[i * dataSizeX + j] = (int)(sum + 0.5f);
            else out[i * dataSizeX + j] = (int)(sum - 0.5f);
        }
    }
    return 0;
}


//////////////////////////////////////////////////////////////////////////////////////////////////
// MAIN FUNCTION - Hybrid MPI+OpenMP Static mapping
//
// Strategy: process 0 reads the image and splits it into equal row chunks.
// MPI_Scatterv sends each chunk to one MPI process.
// Each process applies convolve2D with OpenMP threads on its chunk.
// MPI_Gatherv collects all results back to process 0, which saves the image.
//////////////////////////////////////////////////////////////////////////////////////////////////
int main(int argc, char **argv)
{
    int rank, size;

    // Initialize MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if(argc != 5)
    {
        if(rank == 0) {
            printf("Usage: %s <image-file> <kernel-file> <result-file> <partitions>\n", argv[0]);
            printf("- image_file : source image path (*.ppm)\n");
            printf("- kernel_file: kernel path (text file with 1D kernel matrix)\n");
            printf("- result_file: result image path (*.ppm)\n");
            printf("- partitions : Image partitions\n\n");
        }
        MPI_Finalize();
        return -1;
    }

    long position = 0;
    double tstart = 0, tend = 0, tread = 0, tcopy = 0, tconv = 0, tstore = 0, treadk = 0;
    double start;
    struct timeval tim;
    FILE *fpsrc = NULL, *fpdst = NULL;
    ImagenData source = NULL, output = NULL;
    kernelData kern = NULL;

    // All processes read the kernel file
    // (it is small so there is no problem doing this on every process)
    gettimeofday(&tim, NULL);
    start = tim.tv_sec + (tim.tv_usec / 1000000.0);
    if(rank == 0) tstart = start;
    if((kern = leerKernel(argv[2])) == NULL) {
        MPI_Finalize();
        return -1;
    }
    gettimeofday(&tim, NULL);
    if(rank == 0) treadk = (tim.tv_sec + (tim.tv_usec / 1000000.0)) - start;

    int halo = 0;

    // Only process 0 reads the full image
    if(rank == 0) {
        gettimeofday(&tim, NULL);
        start = tim.tv_sec + (tim.tv_usec / 1000000.0);
        if((source = initimage(argv[1], &fpsrc, 1, halo)) == NULL) {
            MPI_Finalize();
            return -1;
        }
        int totalPixels = source->altura * source->ancho;
        readImage(source, &fpsrc, totalPixels, 0, &position);
        gettimeofday(&tim, NULL);
        tread = (tim.tv_sec + (tim.tv_usec / 1000000.0)) - start;

        // Duplicate image structure to store results
        gettimeofday(&tim, NULL);
        start = tim.tv_sec + (tim.tv_usec / 1000000.0);
        output = duplicateImageData(source, 1, halo);
        duplicateImageChunk(source, output, totalPixels);
        gettimeofday(&tim, NULL);
        tcopy = (tim.tv_sec + (tim.tv_usec / 1000000.0)) - start;
    }

    // Broadcast image dimensions so all processes know the size
    int ancho = 0, altura = 0;
    if(rank == 0) { ancho = source->ancho; altura = source->altura; }
    MPI_Bcast(&ancho,  1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&altura, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // Broadcast kernel dimensions and values to all processes
    MPI_Bcast(&kern->kernelX, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&kern->kernelY, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if(rank != 0) {
        kern->vkern = (float*)malloc(kern->kernelX * kern->kernelY * sizeof(float));
    }
    MPI_Bcast(kern->vkern, kern->kernelX * kern->kernelY, MPI_FLOAT, 0, MPI_COMM_WORLD);

    // Calculate how many rows each process gets (static distribution)
    // Last process gets the remaining rows in case altura is not divisible by size
    int rowsPerProc = altura / size;
    int myRows = (rank == size - 1) ? altura - rowsPerProc * (size - 1) : rowsPerProc;
    int myPixels = myRows * ancho;
    int totalPixels = altura * ancho;

    // Allocate local buffers for input and output
    int *localR    = (int*)malloc(myPixels * sizeof(int));
    int *localG    = (int*)malloc(myPixels * sizeof(int));
    int *localB    = (int*)malloc(myPixels * sizeof(int));
    int *localOutR = (int*)malloc(myPixels * sizeof(int));
    int *localOutG = (int*)malloc(myPixels * sizeof(int));
    int *localOutB = (int*)malloc(myPixels * sizeof(int));

    // Build sendcounts and displacements arrays for Scatterv/Gatherv
    int *sendcounts = NULL, *displs = NULL;
    if(rank == 0) {
        sendcounts = (int*)malloc(size * sizeof(int));
        displs     = (int*)malloc(size * sizeof(int));
        for(int i = 0; i < size; i++) {
            int rows_i = (i == size-1) ? altura - rowsPerProc*(size-1) : rowsPerProc;
            sendcounts[i] = rows_i * ancho;
            displs[i]     = i * rowsPerProc * ancho;
        }
    }

    // Scatter image data: each process receives its chunk of rows
    MPI_Scatterv(rank==0 ? source->R : NULL, sendcounts, displs, MPI_INT,
                 localR, myPixels, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Scatterv(rank==0 ? source->G : NULL, sendcounts, displs, MPI_INT,
                 localG, myPixels, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Scatterv(rank==0 ? source->B : NULL, sendcounts, displs, MPI_INT,
                 localB, myPixels, MPI_INT, 0, MPI_COMM_WORLD);

    // Each process applies convolution on its chunk using OpenMP threads
    // MPI_Wtime is used for time measurement as recommended for MPI programs
    MPI_Barrier(MPI_COMM_WORLD);
    start = MPI_Wtime();
    convolve2D(localR, localOutR, ancho, myRows, kern->vkern, kern->kernelX, kern->kernelY);
    convolve2D(localG, localOutG, ancho, myRows, kern->vkern, kern->kernelX, kern->kernelY);
    convolve2D(localB, localOutB, ancho, myRows, kern->vkern, kern->kernelX, kern->kernelY);
    tconv = MPI_Wtime() - start;

    // Get the maximum convolution time across all processes for reporting
    double tconv_max;
    MPI_Reduce(&tconv, &tconv_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    // Gather results back to process 0
    MPI_Gatherv(localOutR, myPixels, MPI_INT,
                rank==0 ? output->R : NULL, sendcounts, displs, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Gatherv(localOutG, myPixels, MPI_INT,
                rank==0 ? output->G : NULL, sendcounts, displs, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Gatherv(localOutB, myPixels, MPI_INT,
                rank==0 ? output->B : NULL, sendcounts, displs, MPI_INT, 0, MPI_COMM_WORLD);

    // Process 0 saves the final image and prints timing results
    if(rank == 0) {
        gettimeofday(&tim, NULL);
        start = tim.tv_sec + (tim.tv_usec / 1000000.0);
        initfilestore(output, &fpdst, argv[3], &position);
        savingChunk(output, &fpdst, totalPixels, 0);
        fclose(fpdst);
        fclose(fpsrc);
        gettimeofday(&tim, NULL);
        tstore = (tim.tv_sec + (tim.tv_usec / 1000000.0)) - start;

        gettimeofday(&tim, NULL);
        tend = tim.tv_sec + (tim.tv_usec / 1000000.0);

        printf("Imatge: %s\n", argv[1]);
        printf("ISizeX : %d\n", source->ancho);
        printf("ISizeY : %d\n", source->altura);
        printf("kSizeX : %d\n", kern->kernelX);
        printf("kSizeY : %d\n", kern->kernelY);
        printf("MPI processes  : %d\n", size);
        printf("OMP threads/proc: %d\n", omp_get_max_threads());
        printf("%.6lf seconds elapsed for Reading image file.\n", tread);
        printf("%.6lf seconds elapsed for copying image structure.\n", tcopy);
        printf("%.6lf seconds elapsed for Reading kernel matrix.\n", treadk);
        printf("%.6lf seconds elapsed for make the convolution.\n", tconv_max);
        printf("%.6lf seconds elapsed for writing the resulting image.\n", tstore);
        printf("%.6lf seconds elapsed\n", tend - tstart);

        freeImagestructure(&source);
        freeImagestructure(&output);
        free(sendcounts);
        free(displs);
    }

    free(localR); free(localG); free(localB);
    free(localOutR); free(localOutG); free(localOutB);

    MPI_Finalize();
    return 0;
}