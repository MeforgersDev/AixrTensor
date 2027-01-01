/* Actual standalone native C consumer of official DLPack v1.4 declarations.
 * The independent integer/bit oracles never use AixrTensor to compute expected
 * values. All pointer extents refer to actual allocated producer memory. */
#include "aixr_dlpack.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <inttypes.h>

static void ok(int code,const char *expr,int line) {
    if (code) {
        char msg[512]={0}; size_t count=0;
        (void)aixr_dlpack_last_error_message(msg,sizeof(msg),&count);
        fprintf(stderr,"line %d %s: %d %s\n",line,expr,code,msg);
        abort();
    }
}
#define OK(expr) ok((expr),#expr,__LINE__)

typedef struct {
    int count;
    char kind[64];
    char message[128];
} Errors;
static void record_error(void *ctx,const char *kind,const char *message) {
    Errors *e=ctx; e->count++;
    (void)snprintf(e->kind,sizeof(e->kind),"%s",kind);
    (void)snprintf(e->message,sizeof(e->message),"%s",message);
}

static const aixr_dlpack_native_exchange_t *api;
static size_t exact_values=0;
static DLManagedTensorVersioned *fresh(uint8_t code,uint8_t bits,int32_t rank,int64_t *shape) {
    /* Four initialized fields, as in the official prototype contract. */
    DLTensor prototype;
    prototype.device=(DLDevice){kDLCPU,0};
    prototype.dtype=(DLDataType){code,bits,1};
    prototype.ndim=rank;
    prototype.shape=shape;
    Errors e={0}; DLManagedTensorVersioned *managed=NULL;
    assert(api->allocate(&prototype,&managed,&e,record_error)==0);
    assert(e.count==0 && managed);
    assert(managed->version.major==1 && managed->version.minor==4);
    assert(managed->flags==0 && managed->deleter);
    assert(managed->dl_tensor.dtype.code==code && managed->dl_tensor.dtype.bits==bits);
    assert(managed->dl_tensor.ndim==rank);
    if (managed->dl_tensor.data)
        assert((uintptr_t)managed->dl_tensor.data%256==0);
    return managed;
}

static aixr_dlpack_tensor_t tensor(uint8_t code,uint8_t bits,int32_t rank,int64_t *shape,const void *data,size_t bytes) {
    DLManagedTensorVersioned *managed=fresh(code,bits,rank,shape);
    if(bytes) {
        assert(managed->dl_tensor.data);
        for(size_t i=0;i<bytes;i++) assert(((const uint8_t *)managed->dl_tensor.data)[i]==0);
        memcpy(managed->dl_tensor.data,data,bytes);
    }
    aixr_dlpack_tensor_t handle={0};
    OK(api->import_versioned(&managed,bytes,AIXR_DL_COPY,&handle));
    assert(managed==NULL&&handle.token!=0);
    return handle;
}

static void check_copy(aixr_dlpack_tensor_t handle,uint8_t code,uint8_t bits,const void *golden,size_t count) {
    DLManagedTensorVersioned *out=NULL;
    OK(api->export_versioned(handle,AIXR_DL_COPY,&out));
    assert(out&&out->flags==DLPACK_FLAG_BITMASK_IS_COPIED);
    assert(out->dl_tensor.dtype.code==code&&out->dl_tensor.dtype.bits==bits&&out->dl_tensor.dtype.lanes==1);
    if(count) assert(memcmp(out->dl_tensor.data,golden,count*(bits/8u))==0);
    else assert(out->dl_tensor.data==NULL);
    exact_values+=count;
    OK(api->release_managed(&out));
    assert(!out);
}

static void discovery_errors(void) {
    const uint64_t caps=AIXR_DL_CAP_CPU_ALLOCATOR|AIXR_DL_CAP_VERSIONED_COPY|
        AIXR_DL_CAP_NATIVE_INTEGER|AIXR_DL_CAP_NATIVE_COMPACT_FLOAT|AIXR_DL_CAP_NATIVE_COMPLEX|AIXR_DL_CAP_KNOWN_EXTENT;
    api=aixr_dlpack_native_exchange(1,0,sizeof(*api),caps);
    assert(api&&api->version.major==1&&api->version.minor==0);
    assert(api->struct_size==sizeof(*api));
    assert(api->managed_version.major==DLPACK_MAJOR_VERSION&&api->managed_version.minor==DLPACK_MINOR_VERSION);
    assert((api->capabilities&caps)==caps);
    assert(!aixr_dlpack_native_exchange(2,0,sizeof(*api),0));
    assert(!aixr_dlpack_native_exchange(1,1,sizeof(*api),0));
    assert(!aixr_dlpack_native_exchange(1,0,sizeof(*api)+1u,0));
    assert(!aixr_dlpack_native_exchange(1,0,sizeof(*api),AIXR_DL_CAP_GPU));
    assert(!aixr_dlpack_native_exchange(1,0,sizeof(*api),AIXR_DL_CAP_PYTHON_EXCHANGE));
    assert(api==aixr_dlpack_native_exchange(1,0,0,0));
    void *stream=(void *)api;
    assert(api->current_work_stream(kDLCPU,0,&stream)==0 && stream==NULL);
    assert(api->current_work_stream(kDLVulkan,0,&stream)==-1);
    assert(api->dtype_supported((DLDevice){kDLCPU,0},(DLDataType){kDLInt,8,1}));
    assert(!api->dtype_supported((DLDevice){kDLVulkan,0},(DLDataType){kDLInt,8,1}));
    assert(!api->dtype_supported((DLDevice){kDLCPU,0},(DLDataType){kDLUInt,4,1}));
    assert(!api->dtype_supported((DLDevice){kDLCPU,0},(DLDataType){kDLUInt,16,2}));
    assert(!api->dtype_supported((DLDevice){kDLCPU,1},(DLDataType){kDLUInt,16,1}));
    /* Driver-independent official allocator callback signature. */
    DLPackManagedTensorAllocator allocator=api->allocate;
    DLTensor prototype={0};
    int64_t shape[]={2,3};
    prototype.device=(DLDevice){kDLCPU,0};
    prototype.dtype=(DLDataType){kDLUInt,16,1};
    prototype.ndim=2;prototype.shape=shape;
    Errors errors={0}; DLManagedTensorVersioned *managed=NULL;
    shape[0]=-1;
    assert(allocator(&prototype,&managed,&errors,record_error)==-1);
    assert(!managed&&errors.count==1&&!strcmp(errors.kind,"ValueError"));
    shape[0]=INT64_MAX;
    assert(allocator(&prototype,&managed,&errors,record_error)==-1);
    assert(!managed&&errors.count==2);
    shape[0]=2;prototype.device.device_type=kDLVulkan;
    assert(allocator(&prototype,&managed,&errors,record_error)==-1);
    assert(!managed&&errors.count==3&&!strcmp(errors.kind,"BufferError"));
    prototype.device.device_type=kDLCPU;prototype.dtype.bits=4;
    assert(allocator(&prototype,&managed,&errors,record_error)==-1);
    assert(!managed&&errors.count==4&&!strcmp(errors.kind,"BufferError"));
    prototype.dtype.bits=16;prototype.ndim=-1;
    assert(allocator(&prototype,&managed,&errors,record_error)==-1);
    assert(!managed&&errors.count==5);
    prototype.ndim=2;
    assert(allocator(&prototype,NULL,&errors,record_error)==-1&&errors.count==6);
    int64_t empty[]={3,0};managed=fresh(kDLComplex,128,2,empty);
    assert(managed->dl_tensor.data==NULL);
    OK(api->release_managed(&managed));
    puts("Native exchange discovery, allocator callback errors, unsupported capabilities and empty allocation passed");
}

#define TEST_READ(name,scalar,code,bits,values) do { \
    int64_t shape[]={2,2}; \
    scalar actual[4]; size_t required=0; \
    aixr_dlpack_tensor_t h=tensor(code,bits,2,shape,values,sizeof(values)); \
    OK(aixr_dlpack_tensor_read_##name(h,NULL,0,&required)); assert(required==4); \
    memset(actual,0x35,sizeof(actual)); \
    assert(aixr_dlpack_tensor_read_##name(h,actual,3,&required)==AIXR_DL_BUFFER_TOO_SMALL); \
    for(size_t j=0;j<sizeof(actual);j++)assert(((const uint8_t *)actual)[j]==0x35); \
    OK(aixr_dlpack_tensor_read_##name(h,actual,4,&required)); \
    assert(required==4 && memcmp(actual,values,sizeof(values))==0); exact_values+=4; \
    check_copy(h,code,bits,values,4); \
    OK(api->release_tensor(h)); \
    assert(api->release_tensor(h)==AIXR_DL_HANDLE); \
} while(0)

static void integer_roundtrip(void) {
    const int8_t i8[]={INT8_MIN,-1,0,INT8_MAX};
    const int16_t i16[]={INT16_MIN,-1234,0,INT16_MAX};
    const uint16_t u16[]={0,UINT16_MAX,1,32768};
    const uint32_t u32[]={0,UINT32_MAX,UINT32_C(16777217),UINT32_C(2147483648)};
    const uint64_t u64[]={0,UINT64_MAX,UINT64_C(9007199254740993),UINT64_C(9223372036854775808)};
    TEST_READ(i8,int8_t,kDLInt,8,i8);
    TEST_READ(i16,int16_t,kDLInt,16,i16);
    TEST_READ(u16,uint16_t,kDLUInt,16,u16);
    TEST_READ(u32,uint32_t,kDLUInt,32,u32);
    TEST_READ(u64,uint64_t,kDLUInt,64,u64);
    int64_t shape[]={2,2};
    /* Exact signed strides: use 4 real U64 values, reverse inner axis. */
    DLManagedTensorVersioned *managed=fresh(kDLUInt,64,2,shape);
    memcpy(managed->dl_tensor.data,u64,sizeof(u64));
    managed->dl_tensor.byte_offset=8;
    managed->dl_tensor.strides[1]=-1;
    managed->flags=DLPACK_FLAG_BITMASK_READ_ONLY;
    void *original=managed->dl_tensor.data;
    aixr_dlpack_tensor_t h={0};uint8_t borrowed=0;
    OK(api->import_versioned(&managed,sizeof(u64),AIXR_DL_REQUIRE_NO_COPY,&h));
    assert(!managed);OK(aixr_dlpack_tensor_is_borrowed(h,&borrowed));assert(borrowed);
    uint64_t reverse[]={u64[1],u64[0],u64[3],u64[2]},actual[4]={0};size_t n;
    OK(aixr_dlpack_tensor_read_u64(h,actual,4,&n));
    assert(n==4&&memcmp(reverse,actual,sizeof(reverse))==0); exact_values+=4;
    DLManagedTensorVersioned *alias=NULL;
    OK(api->export_versioned(h,AIXR_DL_REQUIRE_NO_COPY,&alias));
    assert(alias->dl_tensor.data==original&&alias->dl_tensor.byte_offset==8&&alias->dl_tensor.strides[1]==-1);
    OK(api->release_tensor(h));
    /* Original managed producer remains live through the alias. */
    uint64_t first=0;memcpy(&first,(const uint8_t *)alias->dl_tensor.data+8,8);assert(first==UINT64_MAX);
    OK(api->import_versioned(&alias,sizeof(u64),AIXR_DL_COPY,&h));
    assert(!alias);check_copy(h,kDLUInt,64,reverse,4);OK(api->release_tensor(h));
    puts("Extended native integer width read, exact endian payload, negative strides and alias lifetime passed");
}

static void integer_arithmetic(void) {
    int64_t shape[]={2,2};
    const uint64_t a[]={UINT64_MAX,UINT64_MAX-1,2,3}, b[]={UINT64_MAX,2,5,4};
    aixr_dlpack_tensor_t x=tensor(kDLUInt,64,2,shape,a,sizeof(a));
    aixr_dlpack_tensor_t y=tensor(kDLUInt,64,2,shape,b,sizeof(b));
    aixr_dlpack_tensor_t result={0};
    assert(aixr_dlpack_integer_binary(x,y,AIXR_DL_MUL,AIXR_DL_CHECKED,&result)==AIXR_DL_OVERFLOW);
    assert(result.token==0);
    OK(aixr_dlpack_integer_binary(x,y,AIXR_DL_MUL,AIXR_DL_WRAPPING,&result));
    /* C unsigned multiply is an independent modulo-2^64 oracle. */
    uint64_t want[4];for(size_t i=0;i<4;i++)want[i]=a[i]*b[i];
    check_copy(result,kDLUInt,64,want,4);OK(api->release_tensor(result));
    OK(aixr_dlpack_integer_binary(x,y,AIXR_DL_MUL,AIXR_DL_SATURATING,&result));
    for(size_t i=0;i<4;i++)want[i]=b[i] && a[i]>UINT64_MAX/b[i] ? UINT64_MAX:a[i]*b[i];
    check_copy(result,kDLUInt,64,want,4);OK(api->release_tensor(result));
    OK(aixr_dlpack_integer_reduce(x,1,AIXR_DL_PRODUCT_REDUCE,AIXR_DL_WRAPPING,&result));
    uint64_t reduced[]={a[0]*a[1],a[2]*a[3]};
    check_copy(result,kDLUInt,64,reduced,2);OK(api->release_tensor(result));
    OK(aixr_dlpack_integer_matmul(x,y,AIXR_DL_WRAPPING,&result));
    for(size_t i=0;i<2;i++)for(size_t j=0;j<2;j++)want[2*i+j]=a[2*i]*b[j]+a[2*i+1]*b[2+j];
    check_copy(result,kDLUInt,64,want,4);OK(api->release_tensor(result));
    OK(api->release_tensor(x));OK(api->release_tensor(y));
    /* A different width is not silently converted. I8 wrapping and saturation. */
    const int8_t c[]={INT8_MIN,INT8_MAX,1,-1},d[]={-1,1,127,-128};
    x=tensor(kDLInt,8,2,shape,c,sizeof(c));y=tensor(kDLInt,8,2,shape,d,sizeof(d));
    OK(aixr_dlpack_integer_binary(x,y,AIXR_DL_ADD,AIXR_DL_SATURATING,&result));
    const int8_t clamped[]={-128,127,127,-128};
    check_copy(result,kDLInt,8,clamped,4);OK(api->release_tensor(result));
    OK(aixr_dlpack_integer_binary(x,y,AIXR_DL_ADD,AIXR_DL_WRAPPING,&result));
    const int8_t wrapped[]={127,-128,-128,127};
    check_copy(result,kDLInt,8,wrapped,4);OK(api->release_tensor(result));
    OK(api->release_tensor(x));OK(api->release_tensor(y));
    puts("Native integer computation through C ABI: exact modulo, checked, saturation, reduction and matmul passed");
}

static void all_compact_words(void) {
    size_t len=65536;
    uint16_t *input=malloc(len*sizeof(*input)),*actual=malloc(len*sizeof(*actual));
    assert(input&&actual);
    for(size_t i=0;i<len;i++)input[i]=(uint16_t)i;
    int64_t shape[]={256,256};
    for(int fmt=0;fmt<2;fmt++) {
        uint8_t code=(uint8_t)(fmt?kDLBfloat:kDLFloat);
        aixr_dlpack_tensor_t h=tensor(code,16,2,shape,input,len*sizeof(*input));
        size_t n=0; memset(actual,0,len*sizeof(*actual));
        if(fmt) OK(aixr_dlpack_tensor_read_bf16_bits(h,actual,len,&n));
        else OK(aixr_dlpack_tensor_read_f16_bits(h,actual,len,&n));
        assert(n==len&&memcmp(input,actual,len*sizeof(*input))==0);
        exact_values+=len;
        check_copy(h,code,16,input,len);OK(api->release_tensor(h));
    }
    free(input);free(actual);
    int64_t matshape[]={2,2};size_t n=0;
    const uint16_t half[]={0x3c00,0x4000,0xc200,0x4400};
    const uint16_t bfloat[]={0x3f80,0x4000,0x4040,0x4080};
    aixr_dlpack_tensor_t a=tensor(kDLFloat,16,2,matshape,half,sizeof(half));
    aixr_dlpack_tensor_t b=tensor(kDLBfloat,16,2,matshape,bfloat,sizeof(bfloat));
    aixr_dlpack_tensor_t result={0};
    OK(aixr_dlpack_compact_matmul(a,b,&result));
    float values[4]={0},golden[]={7,10,9,10};
    OK(aixr_dlpack_tensor_read_f32(result,values,4,&n));
    assert(n==4&&memcmp(values,golden,sizeof(golden))==0); exact_values+=4;
    OK(api->release_tensor(result));OK(api->release_tensor(a));OK(api->release_tensor(b));
    puts("All 65536 F16 and all 65536 BF16 encodings, exact bits, and mixed compact native matmul passed");
}

static void complex_native(void) {
    const uint32_t c64_bits[]={UINT32_C(0x7f800001),UINT32_C(0x80000000),UINT32_C(0xffc00123),UINT32_C(0x7f800000),0,UINT32_MAX,UINT32_C(0x3f800000),UINT32_C(0xbf800000)};
    const uint64_t c128_bits[]={UINT64_C(0x7ff0000000000123),UINT64_C(0x8000000000000000),UINT64_C(0xfff8123456789012),UINT64_C(0x7ff0000000000000),0,UINT64_MAX,UINT64_C(0x3ff0000000000000),UINT64_C(0xbff0000000000000)};
    aixr_dlpack_complex64_t c64[4];
    aixr_dlpack_complex128_t c128[4];
    assert(sizeof(c64)==sizeof(c64_bits)&&sizeof(c128)==sizeof(c128_bits));
    memcpy(c64,c64_bits,sizeof(c64));memcpy(c128,c128_bits,sizeof(c128));
    TEST_READ(complex64,aixr_dlpack_complex64_t,kDLComplex,64,c64);
    TEST_READ(complex128,aixr_dlpack_complex128_t,kDLComplex,128,c128);
    int64_t shape[]={2};
    const aixr_dlpack_complex64_t a[]={{2,3},{-2,1}}, b[]={{4,-5}}, golden[]={{23,2},{-3,14}};
    aixr_dlpack_tensor_t x=tensor(kDLComplex,64,1,shape,a,sizeof(a));
    aixr_dlpack_tensor_t y=tensor(kDLComplex,64,0,NULL,b,sizeof(b));
    aixr_dlpack_tensor_t result={0};
    OK(aixr_dlpack_complex_binary(x,y,AIXR_DL_MUL,&result));
    check_copy(result,kDLComplex,64,golden,2);
    OK(api->release_tensor(result));OK(api->release_tensor(x));OK(api->release_tensor(y));
    puts("Complex64/128 exact pair payloads and native complex multiplication passed");
}

static void compact_complex_words(void) {
    const size_t count=65536;
    aixr_dlpack_complex32_t *words=malloc(count*sizeof(*words)),*got=malloc(count*sizeof(*got));
    assert(words&&got);
    for(size_t i=0;i<count;i++) {
        words[i].re_bits=(uint16_t)i;
        words[i].im_bits=(uint16_t)~(uint16_t)i;
    }
    int64_t shape[]={65536};size_t n;
    for(int fmt=0;fmt<2;fmt++) {
        const uint8_t code=(uint8_t)(fmt?kDLBcomplex:kDLComplex);
        aixr_dlpack_tensor_t h=tensor(code,32,1,shape,words,count*sizeof(*words));
        if(fmt) OK(aixr_dlpack_tensor_read_bcomplex32(h,got,count,&n));
        else OK(aixr_dlpack_tensor_read_complex32(h,got,count,&n));
        assert(n==count&&memcmp(words,got,count*sizeof(*words))==0);
        exact_values+=count;
        check_copy(h,code,32,words,count);OK(api->release_tensor(h));
    }
    free(words);free(got);
    const aixr_dlpack_complex32_t a[]={{0x4000,0x4200}}, b[]={{0x4400,0xc500}}, expected[]={{0x4dc0,0x4000}};
    aixr_dlpack_tensor_t x=tensor(kDLComplex,32,0,NULL,a,sizeof(a));
    aixr_dlpack_tensor_t y=tensor(kDLComplex,32,0,NULL,b,sizeof(b));
    aixr_dlpack_tensor_t result={0};OK(aixr_dlpack_complex_binary(x,y,AIXR_DL_MUL,&result));
    check_copy(result,kDLComplex,32,expected,1);OK(api->release_tensor(result));OK(api->release_tensor(x));OK(api->release_tensor(y));
    const aixr_dlpack_complex32_t ba[]={{0x4000,0x4040}},bb[]={{0x4080,0xc0a0}},be[]={{0x41b8,0x4000}};
    x=tensor(kDLBcomplex,32,0,NULL,ba,sizeof(ba));
    y=tensor(kDLBcomplex,32,0,NULL,bb,sizeof(bb));
    OK(aixr_dlpack_complex_binary(x,y,AIXR_DL_MUL,&result));
    check_copy(result,kDLBcomplex,32,be,1);OK(api->release_tensor(result));OK(api->release_tensor(x));OK(api->release_tensor(y));
    puts("All compact complex F16/BF16 component encodings and arithmetic passed");
}

/* Bounded structured FFI fuzz: every test owns actual allocated metadata
 * and payload, never invents an address. Independently enumerated addresses
 * are compared when accepted; malformed input must consume the producer once
 * after acquisition and leave the output slot unchanged. */
struct fuzz_owner {
    uint8_t bytes[192];
    int64_t shape[2], strides[2];
    int *deleted;
};
static void fuzz_delete(DLManagedTensorVersioned *p) {
    struct fuzz_owner *owner=p->manager_ctx;
    (*owner->deleted)++;
    free(owner);free(p);
}
static uint64_t random_word(uint64_t *state) {
    *state^=*state<<13;*state^=*state>>7;*state^=*state<<17;return *state;
}
static void metadata_corpus(void) {
    const uint8_t codes[]={kDLInt,kDLUInt,kDLFloat,kDLBfloat,kDLComplex,kDLBool,kDLBcomplex};
    const uint8_t bits[]={8,16,32,64,128};
    uint64_t rng=UINT64_C(0xa218b3945f671a87);
    size_t accepted=0,rejected=0;
    for(size_t iteration=0;iteration<8192;iteration++) {
        int deleted=0;
        struct fuzz_owner *m=calloc(1,sizeof(*m));
        DLManagedTensorVersioned *p=calloc(1,sizeof(*p));assert(m&&p);
        m->deleted=&deleted;
        const uint8_t code=codes[random_word(&rng)%7];
        const uint8_t width_bits=bits[random_word(&rng)%5];
        const int64_t width=width_bits/8;
        for(size_t i=0;i<sizeof(m->bytes);i++) {
            uint8_t b=(uint8_t)random_word(&rng);
            m->bytes[i]=(uint8_t)(code==kDLBool? b&1u:b);
        }
        m->shape[0]=(int64_t)(random_word(&rng)%5);
        m->shape[1]=(int64_t)(random_word(&rng)%5);
        m->strides[0]=(int64_t)(random_word(&rng)%15)-7;
        m->strides[1]=(int64_t)(random_word(&rng)%15)-7;
        size_t extent=(size_t)(random_word(&rng)%193);
        uint64_t offset=random_word(&rng)%209;
        p->version=(DLPackVersion){1,4};
        p->manager_ctx=m;p->deleter=fuzz_delete;
        p->flags=DLPACK_FLAG_BITMASK_READ_ONLY;
        p->dl_tensor=(DLTensor){
            .data=m->bytes,.device={kDLCPU,0},.ndim=2,.dtype={code,width_bits,1},
            .shape=m->shape,.strides=m->strides,.byte_offset=offset,
        };
        const int dtype_ok=(code==kDLInt||code==kDLUInt)?width_bits<=64:
            code==kDLFloat?(width_bits==16||width_bits==32||width_bits==64):
            code==kDLBfloat?width_bits==16:
            code==kDLComplex?(width_bits==32||width_bits==64||width_bits==128):code==kDLBcomplex?width_bits==32:width_bits==8;
        int valid=dtype_ok && offset<=extent;
        uint8_t expected[256];size_t bytes=0;
        for(int64_t i=0;i<m->shape[0];i++) {
            for(int64_t j=0;j<m->shape[1];j++) {
                int64_t address=(int64_t)offset+(i*m->strides[0]+j*m->strides[1])*width;
                if(address<0 || address+width>(int64_t)extent) {valid=0;continue;}
                memcpy(expected+bytes,m->bytes+address,(size_t)width);bytes+=(size_t)width;
            }
        }
        /* Independent faults that must fail before data copy. */
        switch(random_word(&rng)%9) {
        case 0: p->version.major=99;valid=0;break;
        case 1: p->version.minor=5;valid=0;break;
        case 2: p->dl_tensor.dtype.lanes=2;valid=0;break;
        case 3: p->dl_tensor.device.device_type=kDLVulkan;valid=0;break;
        case 4: p->flags=UINT64_C(1)<<40;valid=0;break;
        case 5: p->dl_tensor.ndim=-1;valid=0;break;
        case 6: p->dl_tensor.strides=NULL;valid=0;break;
        default: break;
        }
        aixr_dlpack_tensor_t h={UINT64_C(0x38)};
        const int status=api->import_versioned(&p,extent,AIXR_DL_COPY,&h);
        assert(!p&&deleted==1);
        if(valid) {
            OK(status);assert(h.token!=UINT64_C(0x38));
            check_copy(h,code,width_bits,expected,bytes/(size_t)width);
            OK(api->release_tensor(h));accepted++;
        } else {
            assert(status!=0&&h.token==UINT64_C(0x38));rejected++;
        }
    }
    assert(accepted+rejected==8192);
    printf("Bounded managed C corpus: %zu accepted, %zu rejected, 8192 exact deleters\n",accepted,rejected);
}

static void known_backing(void) {
    int64_t shape[]={2,2};
    DLManagedTensorVersioned *p=fresh(kDLUInt,64,2,shape);
    const uint64_t values[]={11,22,33,44},reversed[]={22,11,44,33};
    memcpy(p->dl_tensor.data,values,sizeof(values));
    p->dl_tensor.strides[1]=-1;p->dl_tensor.byte_offset=8;
    aixr_dlpack_tensor_t h={0};
    OK(api->import_self_allocated(&p,AIXR_DL_COPY,&h));assert(!p);
    check_copy(h,kDLUInt,64,reversed,4);OK(api->release_tensor(h));
    for(int fault=0;fault<5;fault++) {
        p=fresh(kDLUInt,64,2,shape);
        int64_t unrelated_shape[]={2,2};
        uint64_t unrelated_data[4]={0};
        switch(fault) {
        case 0:p->dl_tensor.ndim=3;break;
        case 1:p->dl_tensor.shape=unrelated_shape;break;
        case 2:p->dl_tensor.data=unrelated_data;break;
        case 3:p->manager_ctx=NULL;break;
        default:p->deleter=NULL;break;
        }
        h.token=777;
        assert(api->import_self_allocated(&p,AIXR_DL_COPY,&h)!=0);
        assert(!p&&h.token==777);
    }
    p=fresh(kDLUInt,64,2,shape);
    p->dl_tensor.shape[0]=3;
    assert(aixr_dlpack_import_versioned_copy(&p,48,&h)==AIXR_DL_BOUNDS);
    assert(!p&&h.token==777);
    DLManagedTensorVersioned foreign={0};
    p=&foreign;
    assert(api->import_self_allocated(&p,AIXR_DL_COPY,&h)==AIXR_DL_BOUNDS);
    assert(p==&foreign&&h.token==777);
    puts("Known producer extents, metadata provenance and original allocator reclamation passed");
}

int main(void) {
    discovery_errors();
    integer_roundtrip();
    integer_arithmetic();
    all_compact_words();
    complex_native();
    compact_complex_words();
    metadata_corpus();
    known_backing();
    printf("W18 official DLPack consumer passed: %zu exact scalar comparisons\n",exact_values);
    return 0;
}
