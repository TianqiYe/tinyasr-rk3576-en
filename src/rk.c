// RKNN 2.5.0 public matmul API on RK3576. A/C normal layout, B prepacked once.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "rknn_matmul_api.h"

typedef struct {
    rknn_matmul_ctx ctx;
    rknn_tensor_mem *a, *b, *c;
    int m, k, n;
} Plan;

void tiny_free(Plan* p) {
    if (!p) return;
    if (p->a) rknn_destroy_mem(p->ctx,p->a);
    if (p->b) rknn_destroy_mem(p->ctx,p->b);
    if (p->c) rknn_destroy_mem(p->ctx,p->c);
    if (p->ctx) rknn_matmul_destroy(p->ctx);
    free(p);
}
#define CHECK(op) do { int rc=(op); if (rc) { fprintf(stderr, "%s failed (%d)\n",#op,rc); goto fail; } } while(0)
Plan *tiny_new(int m, int k, int n, const float *w) {
    Plan *p=calloc(1,sizeof *p);
    if (!p) return NULL;
    p->m=m; p->k=k; p->n=n;
    rknn_matmul_info info={.M=m,.K=k,.N=n,.type=RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT32,.B_layout=1};
    rknn_matmul_io_attr io={0};
    _Float16 *b=NULL;
    CHECK(rknn_matmul_create(&p->ctx,&info,&io));
    if (io.A.type!=RKNN_TENSOR_FLOAT16 || io.B.type!=RKNN_TENSOR_FLOAT16 || io.C.type!=RKNN_TENSOR_FLOAT32 ||
        io.A.size<2u*m*k || io.B.size<2u*k*n || io.C.size<4u*m*n) goto fail;
    p->a=rknn_create_mem(p->ctx,io.A.size);
    p->b=rknn_create_mem(p->ctx,io.B.size);
    p->c=rknn_create_mem(p->ctx,io.C.size);
    if (!p->a || !p->b || !p->c || !p->a->virt_addr || !p->b->virt_addr || !p->c->virt_addr) goto fail;
    b=malloc((size_t)k*n*sizeof(*b));
    if(!b) goto fail;
    for(int i=0;i<k;i++) for(int j=0;j<n;j++) b[i*n+j]=(_Float16)w[j*k+i];
    CHECK(rknn_B_normal_layout_to_native_layout(b,p->b->virt_addr,k,n,&info));
    CHECK(rknn_mem_sync(p->ctx,p->b,RKNN_MEMORY_SYNC_TO_DEVICE));
    memset(p->a->virt_addr,0,io.A.size);
    CHECK(rknn_matmul_set_io_mem(p->ctx,p->a,&io.A));
    CHECK(rknn_matmul_set_io_mem(p->ctx,p->b,&io.B));
    CHECK(rknn_matmul_set_io_mem(p->ctx,p->c,&io.C));
    free(b); return p;
fail:
    free(b); tiny_free(p); return NULL;
}
int tiny_run(Plan *p, const float *in, int m, const float *bias, float *out) {
    if(m<1 || m>p->m) return -1;
    _Float16 *a=p->a->virt_addr;
    for(int i=0;i<m*p->k;i++) a[i]=(_Float16)in[i];
    // Padded output rows do not influence the real rows in a matrix product.
    CHECK(rknn_mem_sync(p->ctx,p->a,RKNN_MEMORY_SYNC_TO_DEVICE));
    CHECK(rknn_matmul_run(p->ctx));
    CHECK(rknn_mem_sync(p->ctx,p->c,RKNN_MEMORY_SYNC_FROM_DEVICE));
    const float* y=p->c->virt_addr;
    if(bias) {
        for(int i=0;i<m;i++) for(int j=0;j<p->n;j++) out[i*p->n+j]=y[i*p->n+j]+bias[j];
    } else memcpy(out,y,(size_t)m*p->n*sizeof(*out));
    return 0;
fail: return -1;
}
