// T6 independent CUDA measurement, not a runtime dependency.
// Mathematical Model: C[row,col] = sum_k A[row,k]*B[expert,k,col].
// Reference(s): experiments/grouped/HOLDOUT.md. Independent CTA per output tile.
// Applicability: four contiguous expert segments, FP32, K=256 and N=128.
// Simplifications & Omissions: fixed grouped input, no routing, fusion or tensor cores.
// CUDA events enclose graph replays, including any device-side inter-launch gaps.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cstring>

#define CUDA(expr) do { cudaError_t e_ = (expr); if (e_ != cudaSuccess) { \
    fprintf(stderr,"%s: %s\n", #expr, cudaGetErrorString(e_)); exit(2); } } while(0)

constexpr int N=128, K=256, rows=300;
struct Tile { int expert, start, valid; };

template<int M>
__global__ void product(const Tile* map, const float* a, const float* b, float* c) {
    __shared__ float A[M][16], B[16][16];
    const Tile t = map[blockIdx.x / (N/16)];
    const int x = threadIdx.x, y = threadIdx.y;
    const int col = (blockIdx.x % (N/16))*16+x;
    float v=0;
    for (int k=0; k<K; k+=16) {
        A[y][x] = y<t.valid ? a[(t.start+y)*K+k+x] : 0.f;
        #pragma unroll
        for(int i=y; i<16; i+=M)
            B[i][x]=b[(t.expert*K+k+i)*N+col];
        __syncthreads();
        #pragma unroll
        for(int j=0; j<16; ++j)
            v=fmaf(A[y][j], B[j][x], v);
        __syncthreads();
    }
    if (y<t.valid) c[(t.start+y)*N+col]=v;
}

template<int M>
void properties() {
    cudaFuncAttributes f;
    CUDA(cudaFuncGetAttributes(&f,product<M>));
    int blocks;
    CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,product<M>,16*M,0));
    printf(" %d %d %d", f.numRegs, int(f.sharedSizeBytes),blocks);
}

template<int M>
void setup(cudaGraphExec_t* handle, cudaStream_t stream, const int* loads,
           float* a,float* b,float* c,const std::vector<float>& expected) {
    std::vector<Tile> tiles;
    int base=0;
    for(int e=0;e<4;e++){
        for(int r=0;r<loads[e];r+=M)
            tiles.push_back({e,base+r,loads[e]-r<M?loads[e]-r:M});
        base+=loads[e];
    }
    Tile* map;
    CUDA(cudaMalloc(&map,sizeof(Tile)*tiles.size()));
    CUDA(cudaMemcpy(map,tiles.data(),sizeof(Tile)*tiles.size(),cudaMemcpyHostToDevice));
    CUDA(cudaMemset(c,0xff,rows*N*sizeof(float)));
    CUDA(cudaDeviceSynchronize());
    cudaGraph_t graph;
    CUDA(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
    for(int j=0;j<64;j++)
        product<M><<<tiles.size()*(N/16),dim3(16,M),0,stream>>>(map,a,b,c);
    CUDA(cudaStreamEndCapture(stream,&graph));
    CUDA(cudaGraphInstantiate(handle,graph,0));
    CUDA(cudaGraphDestroy(graph));
    CUDA(cudaGraphLaunch(*handle,stream));
    CUDA(cudaStreamSynchronize(stream));
    std::vector<float> out(rows*N);
    CUDA(cudaMemcpy(out.data(),c,rows*N*sizeof(float),cudaMemcpyDeviceToHost));
    if(out!=expected){fprintf(stderr,"incorrect FP32 output M=%d\n",M);exit(3);}
    // map must outlive the graph. All device memory is released at process exit.
}

int main(int argc,char** argv) {
    cudaDeviceProp p;
    CUDA(cudaGetDeviceProperties(&p,0));
    printf("%s|%d %d %d %d %d %d %d",p.name,p.major,p.minor,p.multiProcessorCount,
           p.memoryBusWidth,p.clockRate,p.memoryClockRate,p.l2CacheSize);
    properties<4>(); properties<8>(); properties<16>(); puts("");
    if(argc==1) return 0;  // static audit only
    if(argc!=6 || strcmp(argv[1],"--measure")) return 4;
    int loads[4],sum=0;
    for(int i=0;i<4;i++){
        loads[i]=atoi(argv[i+2]);
        if(loads[i]<=0 || loads[i]>rows) return 4;
        sum+=loads[i];
    }
    if(sum!=rows) return 4;
    std::vector<float> a(rows*K),b(4*K*N),expected(rows*N);
    unsigned seed=741;
    for(auto* v:{&a,&b}) for(float& x:*v){
        seed=1664525u*seed+1013904223u;
        x=float(int(seed>>29)-4);
    }
    int row=0;
    for(int e=0;e<4;e++) for(int i=0;i<loads[e];i++,row++)
        for(int j=0;j<N;j++) for(int k=0;k<K;k++)
            expected[row*N+j]+=a[row*K+k]*b[(e*K+k)*N+j];
    float *da,*db,*dc;
    CUDA(cudaMalloc(&da,4*a.size())); CUDA(cudaMalloc(&db,4*b.size()));
    CUDA(cudaMalloc(&dc,4*expected.size()));
    CUDA(cudaMemcpy(da,a.data(),4*a.size(),cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(db,b.data(),4*b.size(),cudaMemcpyHostToDevice));
    cudaStream_t s;
    CUDA(cudaStreamCreate(&s));
    cudaGraphExec_t g[3];
    setup<4>(&g[0],s,loads,da,db,dc,expected);
    setup<8>(&g[1],s,loads,da,db,dc,expected);
    setup<16>(&g[2],s,loads,da,db,dc,expected);
    cudaEvent_t begin,end;
    CUDA(cudaEventCreate(&begin)); CUDA(cudaEventCreate(&end));
    for(int r=-6;r<21;r++) for(int i=0;i<3;i++){
        int j=(i+r+6)%3;
        CUDA(cudaEventRecord(begin,s));
        CUDA(cudaGraphLaunch(g[j],s));
        CUDA(cudaEventRecord(end,s));
        CUDA(cudaEventSynchronize(end));
        float ms;
        CUDA(cudaEventElapsedTime(&ms,begin,end));
        if(r>=0) printf("%d %d %.6f\n",r,4<<j,ms*1e6/64);
    }
    return 0;
}
