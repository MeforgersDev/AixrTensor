/* Transactional batch ownership and failure shape corpus, official DLPack ABI. */
#include "aixr_dlpack.h"
#include <assert.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    DLManagedTensorVersioned managed;
    int64_t shape[3], strides[3], values[64];
    unsigned *calls;
} Producer;
static void destroy(DLManagedTensorVersioned *m) {
    Producer *p=(Producer *)m;
    ++*p->calls;
    free(p);
}
static Producer *new_producer(unsigned *calls, int64_t seed) {
    Producer *p=calloc(1,sizeof(*p));
    assert(p);
    p->calls=calls;
    p->shape[0]=2; p->shape[1]=3;
    p->strides[0]=7; p->strides[1]=-2;
    for(int i=0;i<64;i++)p->values[i]=seed+i*13;
    p->managed.version.major=1;p->managed.version.minor=4;
    p->managed.deleter=destroy;
    DLTensor t={p->values,{kDLCPU,0},2,{kDLInt,64,1},p->shape,p->strides,32};
    p->managed.dl_tensor=t;
    return p;
}
static void expect(aixr_dlpack_tensor_t h,int64_t seed){
    int64_t expected[6],actual[6];size_t n=0;
    for(int i=0;i<2;i++)for(int j=0;j<3;j++)expected[i*3+j]=seed+(4+i*7-j*2)*13;
    assert(aixr_dlpack_tensor_read_i64(h,actual,6,&n)==0&&n==6);
    assert(memcmp(expected,actual,sizeof(actual))==0);
}
int main(void){
    unsigned callbacks=0,success=0,failed=0,scalars=0;
    for(unsigned round=0;round<1024;round++){
        enum{N=5};DLManagedTensorVersioned *sources[N];size_t bytes[N];
        aixr_dlpack_tensor_t outputs[N];
        unsigned mode=round%8; unsigned victim=(round/8)%N;
        for(unsigned i=0;i<N;i++){
            Producer *p=new_producer(&callbacks,(int64_t)(round*71+i*23));
            if(i==victim){
                if(mode==1)p->managed.version.major=99;
                if(mode==2)p->managed.flags=UINT64_C(0x80000000);
                if(mode==3)p->managed.dl_tensor.ndim=-1;
                if(mode==4)p->strides[1]=INT64_MIN;
                if(mode==5)p->shape[0]=-1;
                if(mode==6)p->managed.dl_tensor.dtype.lanes=2;
                if(mode==7)p->managed.dl_tensor.byte_offset=UINT64_MAX;
            }
            sources[i]=&p->managed;bytes[i]=sizeof(p->values);
            outputs[i].token=UINT64_C(0xface);
        }
        unsigned before=callbacks;
        aixr_dlpack_descriptor_info_t info[N],blank[N];
        memset(info,0x5a,sizeof(info));memcpy(blank,info,sizeof(info));
        int inspected=aixr_dlpack_inspect_versioned_batch(sources,bytes,N,info);
        assert(callbacks==before);
        if(mode==0){
            assert(inspected==0);
            for(unsigned i=0;i<N;i++){
                assert(info[i].major==1&&info[i].minor==4&&info[i].rank==2);
                assert(info[i].dtype.code==kDLInt&&info[i].dtype.bits==64&&info[i].dtype.lanes==1);
                assert(info[i].shape[0]==2&&info[i].shape[1]==3&&info[i].shape[2]==0);
                assert(info[i].strides[0]==7&&info[i].strides[1]==-2&&info[i].strides[2]==0);
                assert(info[i].elements==6&&info[i].logical_bytes==48&&info[i].byte_offset==32);
                assert(info[i].min_byte==0&&info[i].max_end==96);
            }
        }else{assert(inspected!=0&&memcmp(info,blank,sizeof(info))==0);}
        int status=aixr_dlpack_import_versioned_batch(sources,bytes,N,outputs);
        assert(callbacks==before+N);
        for(unsigned i=0;i<N;i++)assert(!sources[i]);
        if(mode==0){
            assert(status==0);
            for(unsigned i=0;i<N;i++){expect(outputs[i],(int64_t)(round*71+i*23));scalars+=6;}
            aixr_dlpack_tensor_t bad[N];memcpy(bad,outputs,sizeof(bad));bad[3]=bad[1];
            assert(aixr_dlpack_release_batch(bad,N)!=0);
            for(unsigned i=0;i<N;i++)expect(outputs[i],(int64_t)(round*71+i*23));
            bad[3].token=0;
            assert(aixr_dlpack_release_batch(bad,N)!=0);
            assert(aixr_dlpack_release_batch(outputs,N)==0);
            assert(aixr_dlpack_release_batch(outputs,N)!=0);
            success++;
        }else{
            assert(status!=0);
            for(unsigned i=0;i<N;i++)assert(outputs[i].token==UINT64_C(0xface));
            failed++;
        }
    }
    Producer *p=new_producer(&callbacks,5);
    DLManagedTensorVersioned *dupes[2]={&p->managed,&p->managed};
    size_t bytes[2]={sizeof(p->values),sizeof(p->values)};
    aixr_dlpack_tensor_t untouched[2]={{99},{101}};
    unsigned prior=callbacks;
    assert(aixr_dlpack_import_versioned_batch(dupes,bytes,2,untouched)!=0);
    assert(dupes[0]==dupes[1]&&callbacks==prior&&untouched[0].token==99&&untouched[1].token==101);
    dupes[1]=NULL;
    assert(aixr_dlpack_import_versioned_batch(dupes,bytes,2,untouched)!=0);
    assert(dupes[0]==&p->managed&&callbacks==prior);
    assert(aixr_dlpack_release_versioned(&dupes[0])==0&&callbacks==prior+1);
    printf("W21 atomic native managed batches: %u complete, %u rejected, %u exact scalars, %u producer callbacks\n",success,failed,scalars,callbacks);
    /* Huge broadcast shapes are cheap producer backing but exceed aggregate
       logical copy cap; callbacks still consume both exactly once. */
    Producer *huge0=new_producer(&callbacks,0),*huge1=new_producer(&callbacks,1);
    huge0->managed.dl_tensor.ndim=1;huge1->managed.dl_tensor.ndim=1;
    huge0->shape[0]=16777216;huge1->shape[0]=16777216;
    huge0->strides[0]=0;huge1->strides[0]=0;
    DLManagedTensorVersioned *large[2]={&huge0->managed,&huge1->managed};
    prior=callbacks;untouched[0].token=99;untouched[1].token=101;
    assert(aixr_dlpack_import_versioned_batch(large,bytes,2,untouched)==AIXR_DL_LIMIT);
    assert(!large[0]&&!large[1]&&callbacks==prior+2&&untouched[0].token==99&&untouched[1].token==101);
    /* A batch cannot publish a subset when only one registry slot remains. */
    aixr_dlpack_tensor_t *full=calloc(4095,sizeof(*full));assert(full);
    prior=callbacks;
    for(unsigned start=0;start<4095;start+=255){
        size_t count=4095-start<255?4095-start:255;
        DLManagedTensorVersioned *slots[255];size_t extents[255];
        for(size_t i=0;i<count;i++){
            Producer *q=new_producer(&callbacks,(int64_t)(start+i));
            slots[i]=&q->managed;extents[i]=sizeof(q->values);
        }
        assert(aixr_dlpack_import_versioned_batch(slots,extents,count,full+start)==0);
    }
    assert(callbacks==prior+4095);
    Producer *q0=new_producer(&callbacks,77),*q1=new_producer(&callbacks,88);
    DLManagedTensorVersioned *overflow[2]={&q0->managed,&q1->managed};
    prior=callbacks;
    assert(aixr_dlpack_import_versioned_batch(overflow,bytes,2,untouched)==AIXR_DL_LIMIT);
    assert(callbacks==prior+2&&!overflow[0]&&!overflow[1]&&untouched[0].token==99&&untouched[1].token==101);
    expect(full[0],0);expect(full[4094],4094);
    /* Exactly one available slot must still be usable. */
    Producer *last=new_producer(&callbacks,100);DLManagedTensorVersioned *one=&last->managed;
    aixr_dlpack_tensor_t final={0};
    assert(aixr_dlpack_import_versioned_batch(&one,bytes,1,&final)==0);expect(final,100);
    assert(aixr_dlpack_release_batch(&final,1)==0);
    for(unsigned start=0;start<4095;start+=255){
        size_t count=4095-start<255?4095-start:255;
        assert(aixr_dlpack_release_batch(full+start,count)==0);
    }
    free(full);
    puts("W21 aggregate byte cap and atomic registry quota: 4095 retained handles, two-token overflow no partial publication, one remaining slot usable");
    /* All 17 supported representations share one transaction. Compare raw
       logical payload bytes against an independent byte-address oracle. */
    static const DLDataType schemas[17]={
        {kDLFloat,32,1},{kDLFloat,64,1},{kDLInt,8,1},{kDLInt,16,1},
        {kDLInt,32,1},{kDLInt,64,1},{kDLUInt,8,1},{kDLUInt,16,1},
        {kDLUInt,32,1},{kDLUInt,64,1},{kDLFloat,16,1},{kDLBfloat,16,1},
        {kDLComplex,32,1},{kDLBcomplex,32,1},{kDLComplex,64,1},{kDLComplex,128,1},{kDLBool,8,1}
    };
    unsigned mixed_scalars=0,mixed_bytes=0;
    prior=callbacks;
    for(unsigned round=0;round<32;round++){
        DLManagedTensorVersioned *slots[17];size_t extents[17];
        aixr_dlpack_tensor_t handles[17];unsigned char oracle[17][96];size_t widths[17];
        for(unsigned variant=0;variant<17;variant++){
            Producer *q=new_producer(&callbacks,0);
            unsigned char *raw=(unsigned char *)q->values;
            size_t width=schemas[variant].bits/8; widths[variant]=width;
            q->managed.dl_tensor.dtype=schemas[variant];q->managed.dl_tensor.byte_offset=width*4;
            for(size_t b=0;b<sizeof(q->values);b++){
                raw[b]=(unsigned char)(round*91+variant*37+b*23);
                if(schemas[variant].code==kDLBool)raw[b]=(unsigned char)((round+b)%2);
            }
            for(unsigned i=0;i<2;i++)for(unsigned j=0;j<3;j++){
                size_t index=4+i*7-j*2;
                memcpy(oracle[variant]+(i*3+j)*width,raw+index*width,width);
            }
            slots[variant]=&q->managed;extents[variant]=sizeof(q->values);
        }
        assert(aixr_dlpack_import_versioned_batch(slots,extents,17,handles)==0);
        for(unsigned variant=0;variant<17;variant++){
            DLManagedTensorVersioned *copy=NULL;
            assert(aixr_dlpack_export_versioned_copy(handles[variant],&copy)==0&&copy);
            assert(copy->dl_tensor.dtype.code==schemas[variant].code&&copy->dl_tensor.dtype.bits==schemas[variant].bits);
            size_t count=6*widths[variant];
            assert(memcmp((const unsigned char *)copy->dl_tensor.data+copy->dl_tensor.byte_offset,oracle[variant],count)==0);
            mixed_scalars+=6;mixed_bytes+=(unsigned)count;
            assert(aixr_dlpack_release_versioned(&copy)==0&&!copy);
        }
        assert(aixr_dlpack_release_batch(handles,17)==0);
    }
    assert(callbacks==prior+544);
    printf("W21 mixed native batch: 17 dtypes, %u exact scalar payloads, %u exact bytes, 544 producer callbacks\n",mixed_scalars,mixed_bytes);
    return 0;
}
