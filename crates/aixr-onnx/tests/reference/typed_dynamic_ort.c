/* Independent official ORT CPU runner for generated six-dtype fixtures.
 * AXTBIN01 is only a test transport; ORT receives its own allocated buffers.
 * No Aixr runtime is linked. Optimizer disabled for operator parity. */
#include <onnxruntime_c_api.h>
#include <assert.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { MAX_VALUES=256, MAX_RANK=16, MAX_BYTES=64*1024*1024 };
static void checked(const OrtApi *api, OrtStatus *s){
    if(s){fprintf(stderr,"ORT: %s\n",api->GetErrorMessage(s));api->ReleaseStatus(s);exit(1);}
}
static void die(const char *s){fprintf(stderr,"%s\n",s);exit(1);}
typedef struct{uint8_t *cursor,*end;} reader;
static uint8_t *take(reader *r,size_t n){
    if((size_t)(r->end-r->cursor)<n)die("truncated fixture");
    uint8_t *v=r->cursor;r->cursor+=n;return v;
}
static uint64_t number(reader *r,size_t n){
    uint8_t *p=take(r,n);uint64_t v=0;
    for(size_t i=0;i<n;i++){v|=((uint64_t)p[i])<<(8*i);}
    return v;
}
static void write_bytes(FILE *f,const void *data,size_t n){if(n&&fwrite(data,1,n,f)!=n)die("output write failed");}
static void write_num(FILE *f,uint64_t v,size_t n){
    uint8_t b[8];for(size_t i=0;i<n;i++)b[i]=(uint8_t)(v>>(8*i));write_bytes(f,b,n);
}
static ONNXTensorElementDataType dtype(unsigned code){
    switch(code){
        case 1:return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        case 2:return ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE;
        case 3:return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
        case 4:return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
        case 5:return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
        case 6:return ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL;
        default:die("unsupported dtype code");return 0;
    }
}
static unsigned code(ONNXTensorElementDataType dt){
    for(unsigned i=1;i<=6;i++)if(dtype(i)==dt)return i;
    die("unsupported result dtype");return 0;
}
static size_t width(unsigned c){
    const size_t sizes[]={0,4,8,4,8,1,1};
    if(c<1||c>6)die("bad dtype");
    return sizes[c];
}
typedef struct {char *name; OrtValue *value;} named;
static int cmp(const void *a,const void *b){return strcmp(((const named*)a)->name,((const named*)b)->name);}
#ifdef AIXR_SEQUENCE_OUTPUT
static size_t write_tensor(const OrtApi *api,FILE *f,OrtValue *v,const char *name){
    OrtTensorTypeAndShapeInfo *info=NULL;size_t n=0,rank=0;ONNXTensorElementDataType dt;
    int64_t dims[MAX_RANK];
    checked(api,api->GetTensorTypeAndShape(v,&info));
    checked(api,api->GetTensorElementType(info,&dt));
    checked(api,api->GetDimensionsCount(info,&rank));if(rank>MAX_RANK)die("sequence result rank");
    checked(api,api->GetDimensions(info,dims,rank));
    checked(api,api->GetTensorShapeElementCount(info,&n));api->ReleaseTensorTypeAndShapeInfo(info);
    unsigned c=code(dt);if(n>MAX_BYTES/width(c))die("sequence result bytes");
    size_t payload=n*width(c),length=strlen(name);
    write_num(f,length,4);write_num(f,c,1);write_num(f,rank,1);write_num(f,0,2);write_num(f,payload,8);
    write_bytes(f,name,length);for(size_t j=0;j<rank;j++)write_num(f,(uint64_t)dims[j],8);
    if(payload){void *data=NULL;checked(api,api->GetTensorMutableData(v,&data));write_bytes(f,data,payload);}
    return n;
}
#endif
int main(int argc,char **argv){
    if(argc!=4)return 2;
    const uint32_t little=1;if(*(const uint8_t*)&little!=1)die("runner requires little-endian host");
    FILE *f=fopen(argv[2],"rb");if(!f)die("input file open");
    if(fseek(f,0,SEEK_END))die("input seek");
    long len=ftell(f);if(len<12||len>MAX_BYTES)die("input size");
    rewind(f); uint8_t *raw=malloc((size_t)len); if(!raw||fread(raw,1,(size_t)len,f)!=(size_t)len)die("input read");
    fclose(f);reader r={raw,raw+(size_t)len};
    if(memcmp(take(&r,8),"AXTBIN01",8))die("bad magic");
    size_t inputs=(size_t)number(&r,4);if(inputs>MAX_VALUES)die("too many inputs");
    const OrtApiBase *base=OrtGetApiBase();assert(base);
    if(strcmp(base->GetVersionString(),"1.22.0"))return 2;
    const OrtApi *api=base->GetApi(ORT_API_VERSION);assert(api);
    OrtEnv *env=NULL;OrtSessionOptions *opt=NULL;OrtSession *session=NULL;OrtAllocator *alloc=NULL;
    checked(api,api->CreateEnv(ORT_LOGGING_LEVEL_WARNING,"aixr-typed-dynamic",&env));
    checked(api,api->CreateSessionOptions(&opt));
    checked(api,api->SetIntraOpNumThreads(opt,1));
    checked(api,api->SetInterOpNumThreads(opt,1));
    checked(api,api->SetSessionGraphOptimizationLevel(opt,ORT_DISABLE_ALL));
    checked(api,api->CreateSession(env,argv[1],opt,&session));
    checked(api,api->GetAllocatorWithDefaultOptions(&alloc));
    const char *input_names[MAX_VALUES]={0};const OrtValue *input_vals[MAX_VALUES]={0};
    for(size_t i=0;i<inputs;i++){
        size_t name_len=(size_t)number(&r,4);
        unsigned c=(unsigned)number(&r,1);size_t rank=(size_t)number(&r,1);
        if(number(&r,2)||rank>MAX_RANK||name_len>128||!name_len)die("invalid header");
        size_t payload=(size_t)number(&r,8);if(payload>MAX_BYTES)die("payload exceeds cap");
        char *name=malloc(name_len+1);if(!name)die("name allocation");
        memcpy(name,take(&r,name_len),name_len);name[name_len]=0;input_names[i]=name;
        int64_t dims[MAX_RANK];size_t count=1;
        for(size_t d=0;d<rank;d++){
            uint64_t n=number(&r,8);if(n>MAX_BYTES)die("dim cap");dims[d]=(int64_t)n;
            if(n&&count>MAX_BYTES/(size_t)n)die("element cap");
            count*=n;
        }
        if(count>MAX_BYTES/width(c)||count*width(c)!=payload)die("payload shape mismatch");
        OrtValue *v=NULL;checked(api,api->CreateTensorAsOrtValue(alloc,dims,rank,dtype(c),&v));input_vals[i]=v;
        if(payload){void *dest=NULL;checked(api,api->GetTensorMutableData(v,&dest));memcpy(dest,take(&r,payload),payload);}
    }
    if(r.cursor!=r.end)die("trailing fixture data");
    size_t outputs=0;checked(api,api->SessionGetOutputCount(session,&outputs));
    if(outputs>MAX_VALUES)die("output count cap");
    const char *output_names[MAX_VALUES]={0};OrtValue *output_vals[MAX_VALUES]={0};named pairs[MAX_VALUES]={0};
    for(size_t i=0;i<outputs;i++){checked(api,api->SessionGetOutputName(session,i,alloc,&pairs[i].name));output_names[i]=pairs[i].name;}
    checked(api,api->Run(session,NULL,input_names,input_vals,inputs,output_names,outputs,output_vals));
    for(size_t i=0;i<outputs;i++)pairs[i].value=output_vals[i];
    qsort(pairs,outputs,sizeof(named),cmp);
    f=fopen(argv[3],"wb");if(!f)die("output open");
#ifdef AIXR_SEQUENCE_OUTPUT
    size_t flattened=0,values=0;
    for(size_t i=0;i<outputs;i++){
        ONNXType type;
        checked(api,api->GetValueType(pairs[i].value,&type));
        if(type==ONNX_TYPE_SEQUENCE){
            size_t n=0;checked(api,api->GetValueCount(pairs[i].value,&n));if(n>MAX_VALUES)die("sequence result count");
            flattened+=n+1;
        }else if(type==ONNX_TYPE_TENSOR)flattened++;
        else die("unexpected value type");
    }
    write_bytes(f,"AXTBIN01",8);write_num(f,flattened,4);
    for(size_t i=0;i<outputs;i++){
        ONNXType type;checked(api,api->GetValueType(pairs[i].value,&type));
        if(type==ONNX_TYPE_SEQUENCE){
            size_t n=0;char name[256];checked(api,api->GetValueCount(pairs[i].value,&n));
            for(size_t j=0;j<n;j++){
                OrtValue *v=NULL;
                int len=snprintf(name,sizeof(name),"%s__%04zu",pairs[i].name,j);
                if(len<0||(size_t)len>=sizeof(name))die("sequence member name overflow");
                checked(api,api->GetValue(pairs[i].value,(int)j,alloc,&v));
                values+=write_tensor(api,f,v,name);api->ReleaseValue(v);
            }
            int len=snprintf(name,sizeof(name),"%s__length",pairs[i].name);
            if(len<0||(size_t)len>=sizeof(name))die("sequence name overflow");
            write_num(f,(size_t)len,4);write_num(f,4,1);write_num(f,0,1);write_num(f,0,2);write_num(f,8,8);
            write_bytes(f,name,(size_t)len);write_num(f,n,8);values++;
        }else values+=write_tensor(api,f,pairs[i].value,pairs[i].name);
        api->ReleaseValue(pairs[i].value);checked(api,api->AllocatorFree(alloc,pairs[i].name));
    }
#else
    write_bytes(f,"AXTBIN01",8);write_num(f,outputs,4);size_t values=0;
    for(size_t i=0;i<outputs;i++){
        OrtTensorTypeAndShapeInfo *info=NULL;size_t rank=0,n=0;ONNXTensorElementDataType dt;
        checked(api,api->GetTensorTypeAndShape(pairs[i].value,&info));checked(api,api->GetTensorElementType(info,&dt));
        checked(api,api->GetDimensionsCount(info,&rank));if(rank>MAX_RANK)die("output rank");
        int64_t dims[MAX_RANK];checked(api,api->GetDimensions(info,dims,rank));
        checked(api,api->GetTensorShapeElementCount(info,&n));api->ReleaseTensorTypeAndShapeInfo(info);
        unsigned c=code(dt);if(n>MAX_BYTES/width(c))die("output bytes cap");
        size_t payload=n*width(c),name_len=strlen(pairs[i].name);
        write_num(f,name_len,4);write_num(f,c,1);write_num(f,rank,1);write_num(f,0,2);write_num(f,payload,8);
        write_bytes(f,pairs[i].name,name_len);
        for(size_t j=0;j<rank;j++){if(dims[j]<0)die("negative result dim");write_num(f,(uint64_t)dims[j],8);}
        if(payload){void *data=NULL;checked(api,api->GetTensorMutableData(pairs[i].value,&data));write_bytes(f,data,payload);}
        values+=n;
        api->ReleaseValue(pairs[i].value);checked(api,api->AllocatorFree(alloc,pairs[i].name));
    }
#endif
    fclose(f);
    for(size_t i=0;i<inputs;i++){api->ReleaseValue((OrtValue*)input_vals[i]);free((void*)input_names[i]);}
    free(raw);api->ReleaseSession(session);api->ReleaseSessionOptions(opt);api->ReleaseEnv(env);
    printf("ORT 1.22.0 native typed/dynamic %zu outputs, %zu values\n",outputs,values);
    return 0;
}
