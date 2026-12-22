// Mathematical Model: Compute the same FP32 dot products as benchmark.cu.
// On each K tile, 4*M threads load aligned float4 A chunks, and 64 threads
// load aligned float4 B chunks. Invalid A rows are zero without a global read.
// Reference(s): benchmark.cu and V3_PROTOCOL.md.
// Applicability: N=128, K=256, fixed 16-column CTAs and M in {4,8,16}.
// Simplifications & Omissions: No ragged N/K. Uses the original FMA order,
// shared layouts, and grouped row mapping. Graph timing includes launch gaps.
#define main original_t6_entrypoint
#include "benchmark.cu"
#undef main

template<int M>
__global__ void vector_product(const Tile* map, const float* a, const float* b, float* c) {
    static_assert(N % 16 == 0 && K % 16 == 0);
    __shared__ float A[M][16], B[16][16];
    const Tile t = map[blockIdx.x / (N/16)];
    const int x = threadIdx.x, y = threadIdx.y, lane = y*16+x;
    const int base_col = (blockIdx.x % (N/16))*16;
    const int col = base_col+x;
    float v = 0;
    for (int k=0; k<K; k+=16) {
        if (lane < 4*M) {
            const int row = lane/4, offset = (lane%4)*4;
            float4 values = make_float4(0, 0, 0, 0);
            if (row < t.valid)
                values = *reinterpret_cast<const float4*>(a+(t.start+row)*K+k+offset);
            A[row][offset]=values.x; A[row][offset+1]=values.y;
            A[row][offset+2]=values.z; A[row][offset+3]=values.w;
        }
        if (lane < 64) {
            const int row = lane/4, offset = (lane%4)*4;
            const float4 values = *reinterpret_cast<const float4*>(
                b+(t.expert*K+k+row)*N+base_col+offset);
            B[row][offset]=values.x; B[row][offset+1]=values.y;
            B[row][offset+2]=values.z; B[row][offset+3]=values.w;
        }
        __syncthreads();
        #pragma unroll
        for(int j=0; j<16; ++j) v=fmaf(A[y][j], B[j][x], v);
        __syncthreads();
    }
    if (y<t.valid) c[(t.start+y)*N+col]=v;
}

template<int M>
void setup_vector(cudaGraphExec_t* handle, cudaStream_t stream, const int* loads,
                  float* a, float* b, float* c, const std::vector<float>& expected) {
    std::vector<Tile> tiles;
    int base=0;
    for (int e=0; e<4; ++e) {
        for (int row=0; row<loads[e]; row+=M)
            tiles.push_back({e,base+row,loads[e]-row<M?loads[e]-row:M});
        base+=loads[e];
    }
    Tile* map;
    CUDA(cudaMalloc(&map,sizeof(Tile)*tiles.size()));
    CUDA(cudaMemcpy(map,tiles.data(),sizeof(Tile)*tiles.size(),cudaMemcpyHostToDevice));
    CUDA(cudaMemset(c,0xff,rows*N*sizeof(float)));
    CUDA(cudaDeviceSynchronize());
    cudaGraph_t graph;
    CUDA(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
    for (int j=0; j<64; ++j)
        vector_product<M><<<tiles.size()*(N/16),dim3(16,M),0,stream>>>(map,a,b,c);
    CUDA(cudaStreamEndCapture(stream,&graph));
    CUDA(cudaGraphInstantiate(handle,graph,0));
    CUDA(cudaGraphDestroy(graph));
    CUDA(cudaGraphLaunch(*handle,stream));
    CUDA(cudaStreamSynchronize(stream));
    std::vector<float> out(rows*N);
    CUDA(cudaMemcpy(out.data(),c,rows*N*sizeof(float),cudaMemcpyDeviceToHost));
    if (out!=expected) { fprintf(stderr,"incorrect vector output M=%d\n",M); exit(3); }
}

template<int M>
void vector_properties() {
    cudaFuncAttributes attr;
    int blocks;
    CUDA(cudaFuncGetAttributes(&attr,vector_product<M>));
    CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,vector_product<M>,16*M,0));
    printf("vector %d %d %d %d\n",M,attr.numRegs,int(attr.sharedSizeBytes),blocks);
}

int main(int argc,char** argv) {
    if (argc==1) {
        original_t6_entrypoint(argc,argv);
        vector_properties<4>(); vector_properties<8>(); vector_properties<16>();
        return 0;
    }
    if (argc!=6 || (strcmp(argv[1],"--measure") && strcmp(argv[1],"--check"))) return 4;
    int loads[4],sum=0;
    for(int i=0;i<4;i++){
        loads[i]=atoi(argv[i+2]);
        if (loads[i]<=0 || loads[i]>rows) return 4;
        sum+=loads[i];
    }
    if (sum!=rows) return 4;
    std::vector<float> a(rows*K), b(4*K*N), expected(rows*N);
    unsigned seed=741;
    for (auto* values:{&a,&b}) for(float& x:*values) {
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
    cudaStream_t stream;
    CUDA(cudaStreamCreate(&stream));
    cudaGraphExec_t graphs[6];
    setup<4>(&graphs[0],stream,loads,da,db,dc,expected);
    setup<8>(&graphs[1],stream,loads,da,db,dc,expected);
    setup<16>(&graphs[2],stream,loads,da,db,dc,expected);
    setup_vector<4>(&graphs[3],stream,loads,da,db,dc,expected);
    setup_vector<8>(&graphs[4],stream,loads,da,db,dc,expected);
    setup_vector<16>(&graphs[5],stream,loads,da,db,dc,expected);
    if (!strcmp(argv[1],"--check")) { puts("six graphs match CPU oracle"); return 0; }
    cudaEvent_t begin,end;
    CUDA(cudaEventCreate(&begin)); CUDA(cudaEventCreate(&end));
    for (int round=-6; round<21; ++round) for (int i=0; i<6; ++i) {
        const int j=(i+round+6)%6;
        CUDA(cudaEventRecord(begin,stream));
        CUDA(cudaGraphLaunch(graphs[j],stream));
        CUDA(cudaEventRecord(end,stream));
        CUDA(cudaEventSynchronize(end));
        float ms;
        CUDA(cudaEventElapsedTime(&ms,begin,end));
        if (round>=0) printf("%d %s %d %.6f\n",round,j<3?"scalar":"vector",4<<(j%3),ms*1e6/64);
    }
    return 0;
}
