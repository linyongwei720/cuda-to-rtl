#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

__global__ void vector_add(const unsigned *a,const unsigned *b,unsigned *c,unsigned n) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) c[i]=a[i]+b[i];
}

static void check(cudaError_t result) {
    if(result!=cudaSuccess) { fprintf(stderr,"CUDA subset error: %s\n",cudaGetErrorString(result));exit(2); }
}
int main(int argc,char **argv) {
    unsigned n=argc>1 ? unsigned(strtoul(argv[1],0,10)) : 37;
    if(n==0 || n>96) return 3;
    unsigned *a=(unsigned *)malloc(n*4),*b=(unsigned *)malloc(n*4),*c=(unsigned *)malloc(n*4);
    if(!a || !b || !c)return 4;
    unsigned *da=0,*db=0,*dc=0;
    check(cudaMalloc(&da,n*4));check(cudaMalloc(&db,n*4));check(cudaMalloc(&dc,n*4));
    for(unsigned pass=0;pass<2;++pass) {
        for(unsigned i=0;i<n;++i) {
            a[i]=pass ? 0xffffffffu-i : 17u*i+3u;
            b[i]=pass ? i+2u : 31u*i+7u;
        }
        check(cudaMemcpy(da,a,n*4,cudaMemcpyHostToDevice));
        check(cudaMemcpy(db,b,n*4,cudaMemcpyHostToDevice));
        vector_add<<<(n+31)/32,32>>>(da,db,dc,n);
        check(cudaGetLastError());check(cudaDeviceSynchronize());
        check(cudaMemcpy(c,dc,n*4,cudaMemcpyDeviceToHost));
        for(unsigned i=0;i<n;++i) if(c[i]!=a[i]+b[i]) {
            fprintf(stderr,"Mismatch pass=%u lane=%u got=%u expected=%u\n",pass,i,c[i],a[i]+b[i]);return 5;
        }
    }
    check(cudaFree(da));check(cudaFree(db));check(cudaFree(dc));free(a);free(b);free(c);
    printf("HOST PASS N=%u normal/overflow through RTL\n",n);return 0;
}
