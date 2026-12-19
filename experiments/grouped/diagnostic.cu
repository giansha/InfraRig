// Post-reveal, compile using the frozen benchmark prefix (see diagnosis.py).
// Mathematical Model: bracket each 64-node graph with two clock samples.
//   f_GHz = delta(clock64) / delta(globaltimer_ns) within one thread.
// Reference(s): CUDA Programming Guide 7.13, PTX Special Registers.
// Applicability: two fixed T6 loads, 3x6 interleaved projections and an
//   empty graph control with identical node count. No persistence settings.
// Simplifications & Omissions: adjacent samples, not instantaneous SM traces.
//   Empty graph latency is a control, not an additive overhead estimate.

struct Clock { unsigned long long cycles,ns; };
__device__ __forceinline__ unsigned long long timer_ns() {
    unsigned long long x;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(x));
    return x;
}
__global__ void sample(Clock* p) {
    auto t=timer_ns();
    auto a=clock64();
    while(clock64()-a < 131072) {}
    auto b=clock64();
    p->ns=timer_ns()-t;
    p->cycles=b-a;
}
__global__ void noop() {}

// Fixed-trip loads use i=y+j*M for j in [0,16/M), exactly the same B rows
// as the frozen kernel. Prefetch keeps the next tile in thread registers
// until every warp has consumed the current shared tile. The FMA order,
// barrier count, inputs and outputs are unchanged. Codegen may change.
template<int M, bool Ahead>
__global__ void staged(const Tile* map,const float* a,const float* b,float* c) {
    __shared__ float A[M][16], B[16][16];
    const Tile t=map[blockIdx.x/(N/16)];
    const int x=threadIdx.x, y=threadIdx.y;
    const int col=(blockIdx.x%(N/16))*16+x;
    float v=0, next_a, next_b[16/M];
    auto load=[&](int k) {
        next_a=y<t.valid ? a[(t.start+y)*K+k+x] : 0.f;
        #pragma unroll
        for(int j=0;j<16/M;j++)
            next_b[j]=b[(t.expert*K+k+y+j*M)*N+col];
    };
    if(Ahead) load(0);
    for(int k=0;k<K;k+=16) {
        if(!Ahead) load(k);
        A[y][x]=next_a;
        #pragma unroll
        for(int j=0;j<16/M;j++) B[y+j*M][x]=next_b[j];
        __syncthreads();
        if(Ahead && k+16<K) load(k+16);
        #pragma unroll
        for(int j=0;j<16;j++) v=fmaf(A[y][j],B[j][x],v);
        __syncthreads();
    }
    if(y<t.valid) c[(t.start+y)*N+col]=v;
}

void prepare(cudaGraphExec_t* g,cudaStream_t s,const int* loads) {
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
    setup<4>(&g[0],s,loads,da,db,dc,expected);
    setup<8>(&g[1],s,loads,da,db,dc,expected);
    setup<16>(&g[2],s,loads,da,db,dc,expected);
    setup<4,1>(&g[6],s,loads,da,db,dc,expected);
    setup<8,1>(&g[7],s,loads,da,db,dc,expected);
    setup<16,1>(&g[8],s,loads,da,db,dc,expected);
    setup<4,2>(&g[12],s,loads,da,db,dc,expected);
    setup<8,2>(&g[13],s,loads,da,db,dc,expected);
    setup<16,2>(&g[14],s,loads,da,db,dc,expected);
}

int main() {
    cudaStream_t s;
    CUDA(cudaStreamCreate(&s));
    cudaGraphExec_t g[19];
    int even[]={79,77,73,71},skew[]={263,19,11,7};
    prepare(g,s,even);
    prepare(g+3,s,skew);
    cudaGraph_t empty;
    CUDA(cudaStreamBeginCapture(s,cudaStreamCaptureModeGlobal));
    for(int i=0;i<64;i++) noop<<<1,1,0,s>>>();
    CUDA(cudaStreamEndCapture(s,&empty));
    CUDA(cudaGraphInstantiate(&g[18],empty,0));
    CUDA(cudaGraphLaunch(g[18],s));
    CUDA(cudaStreamSynchronize(s));
    constexpr int rounds=19, count=rounds*19;
    Clock host[2*count],*device;
    CUDA(cudaMalloc(&device,sizeof(host)));
    cudaEvent_t begin,end;
    CUDA(cudaEventCreate(&begin)); CUDA(cudaEventCreate(&end));
    puts("window,round,graph,node_ns,pre_ghz,post_ghz");
    for(int window=0;window<3;window++){
        if(window){
            // Condition at natural GPU clocks without requesting a clock lock.
            CUDA(cudaEventRecord(begin,s));
            float duration=0;
            while(duration<400.f){
                for(int j=0;j<18;j++) CUDA(cudaGraphLaunch(g[j],s));
                CUDA(cudaEventRecord(end,s));
                CUDA(cudaEventSynchronize(end));
                CUDA(cudaEventElapsedTime(&duration,begin,end));
            }
        }
        float times[count];
        for(int i=0;i<count;i++){
            int j=(i*7+i/19)%19;
            sample<<<1,1,0,s>>>(device+2*i);
            CUDA(cudaEventRecord(begin,s));
            CUDA(cudaGraphLaunch(g[j],s));
            CUDA(cudaEventRecord(end,s));
            sample<<<1,1,0,s>>>(device+2*i+1);
            CUDA(cudaEventSynchronize(end));
            CUDA(cudaEventElapsedTime(&times[i],begin,end));
        }
        CUDA(cudaStreamSynchronize(s));
        CUDA(cudaMemcpy(host,device,sizeof(host),cudaMemcpyDeviceToHost));
        for(int i=0;i<count;i++){
            Clock a=host[2*i],b=host[2*i+1];
            printf("%d,%d,%d,%.6f,%.6f,%.6f\n",window,i/19,(i*7+i/19)%19,
                   times[i]*1e6/64,double(a.cycles)/a.ns,double(b.cycles)/b.ns);
        }
    }
    return 0;
}
