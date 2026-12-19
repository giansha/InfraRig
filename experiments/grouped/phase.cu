// Diagnostic twin, compiled after the frozen kernel prefix via diagnosis.py.
// Mathematical Model: one clock sample per warp around two successive
// barrier-delimited windows in each of 16 iterations. Sum elapsed SM
// cycles over iterations. Report one lane per warp from the last launch.
// On the SM with largest within-SM span, split the last warp's lifetime
// from the delay between first and last-finishing warp starts.
// Reference(s): CUDA Programming Guide 7.13, benchmark.cu.
// Applicability: same 36-SM device, T6 K=256 tiles only.
// Simplifications & Omissions: instrumentation changes code generation.
// Elapsed cycles include queueing, other warps and synchronization;
// they are neither active instruction counts nor additive across warps.

struct Trace { unsigned int load, math, start, end, sm; };
__device__ Trace records[3072];

__device__ __forceinline__ unsigned int tick() {
    unsigned int t;
    asm volatile("mov.u32 %0, %%clock;" : "=r"(t) :: "memory");
    return t;
}

template<int M>
__global__ void phases(const Tile* map,const float* a,const float* b,float* c) {
    __shared__ float A[M][16], B[16][16];
    const Tile t=map[blockIdx.x/(N/16)];
    const int x=threadIdx.x, y=threadIdx.y;
    const int col=(blockIdx.x%(N/16))*16+x;
    float v=0;
    unsigned load=0,math=0;
    unsigned sm,begin=tick();
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    for(int k=0;k<K;k+=16) {
        unsigned t0=tick();
        A[y][x]=y<t.valid?a[(t.start+y)*K+k+x]:0.f;
        #pragma unroll
        for(int i=y;i<16;i+=M)
            B[i][x]=b[(t.expert*K+k+i)*N+col];
        __syncthreads();
        unsigned t1=tick();
        #pragma unroll
        for(int j=0;j<16;j++) v=fmaf(A[y][j],B[j][x],v);
        __syncthreads();
        unsigned t2=tick();
        load+=t1-t0;
        math+=t2-t1;
    }
    if(y<t.valid) c[(t.start+y)*N+col]=v;
    if(!x && !(y%2)) records[blockIdx.x*(M/2)+y/2]={load,math,begin,tick(),sm};
}

int main(){
    cudaStream_t s;
    CUDA(cudaStreamCreate(&s));
    cudaGraphExec_t g[18];
    int even[]={79,77,73,71},skew[]={263,19,11,7};
    prepare(g,s,even);
    prepare(g+3,s,skew);
    cudaEvent_t begin,end;
    CUDA(cudaEventCreate(&begin)); CUDA(cudaEventCreate(&end));
    CUDA(cudaEventRecord(begin,s));
    float ms=0;
    while(ms<400){
        for(int i=0;i<12;i++) CUDA(cudaGraphLaunch(g[i],s));
        CUDA(cudaEventRecord(end,s)); CUDA(cudaEventSynchronize(end));
        CUDA(cudaEventElapsedTime(&ms,begin,end));
    }
    puts("round,graph,node_ns,load_cycles,math_cycles,warps,sms,peak_warps,span_cycles,late_cycles,tail_cycles,tail_load,tail_math");
    for(int r=0;r<12;r++) for(int i=0;i<12;i++){
        int j=(r+i*5)%12;
        void* buf;
        CUDA(cudaGetSymbolAddress(&buf,records));
        CUDA(cudaMemsetAsync(buf,0,sizeof(records),s));
        CUDA(cudaEventRecord(begin,s));
        CUDA(cudaGraphLaunch(g[j],s));
        CUDA(cudaEventRecord(end,s)); CUDA(cudaEventSynchronize(end));
        CUDA(cudaEventElapsedTime(&ms,begin,end));
        Trace stats[3072];
        CUDA(cudaMemcpyFromSymbol(stats,records,sizeof(stats)));
        double a=0,b=0;
        int count=0;
        unsigned first[256]={},last[256]={},entries[256]={},busy[256]={};
        Trace slow[256]={};
        for(auto t:stats) if(t.load){
            a+=t.load; b+=t.math; ++count;
            if(t.sm>=256) return 4;
            auto id=t.sm;
            if(!entries[id] || int(t.start-first[id])<0) first[id]=t.start;
            if(!entries[id] || int(t.end-last[id])>0) {
                last[id]=t.end;
                busy[id]=t.end-t.start;
                slow[id]=t;
            }
            ++entries[id];
        }
        unsigned span=0,sms=0,peak=0,tail=0,critical=0;
        for(int id=0;id<256;id++) if(entries[id]){
            ++sms;
            if(peak<entries[id]) peak=entries[id];
            if(span<last[id]-first[id]){
                span=last[id]-first[id];
                tail=busy[id];
                critical=id;
            }
        }
        printf("%d,%d,%.4f,%.3f,%.3f,%d,%u,%u,%u,%u,%u,%u,%u\n",r,j,ms*1e6/64,
               count?a/count:0,count?b/count:0,count,sms,peak,span,span-tail,tail,
               slow[critical].load,slow[critical].math);
    }
    return 0;
}
