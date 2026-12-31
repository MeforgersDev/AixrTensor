/* Optional official ORT1.22 comparison, generated same MatMul→Add→Mul→Relu
 * ModelProto using the standard wire fields. No vendor source copied. */
#ifndef AIXR_PREPARED_CPU_ORT_REFERENCE_H
#define AIXR_PREPARED_CPU_ORT_REFERENCE_H
#include <onnxruntime_c_api.h>
typedef struct {uint8_t bytes[2048];size_t n;} RefProto;
static void ref_byte(RefProto *m,uint8_t v){assert(m->n<sizeof(m->bytes));m->bytes[m->n++]=v;}
static void ref_var(RefProto *m,uint64_t v){while(v>=128){ref_byte(m,(uint8_t)((v&127)|128));v>>=7;}ref_byte(m,(uint8_t)v);}
static void ref_int(RefProto *m,unsigned k,uint64_t v){ref_var(m,(uint64_t)k<<3);ref_var(m,v);}
static void ref_bytes(RefProto *m,unsigned k,const void *data,size_t len){
 ref_var(m,((uint64_t)k<<3)|2);ref_var(m,len);assert(len<=sizeof(m->bytes)-m->n);memcpy(m->bytes+m->n,data,len);m->n+=len;
}
static void ref_text(RefProto *m,unsigned k,const char *s){ref_bytes(m,k,s,strlen(s));}
static void ref_sub(RefProto *m,unsigned k,RefProto part){ref_bytes(m,k,part.bytes,part.n);}
static RefProto ref_node(const char *op,const char *a,const char *b,const char *out){
 RefProto node={0};ref_text(&node,1,a);if(b)ref_text(&node,1,b);ref_text(&node,2,out);ref_text(&node,4,op);return node;
}
static RefProto ref_info(const char *name,const int64_t *dims,size_t rank){
 RefProto v={0},type={0},tensor={0},shape={0};
 for(size_t i=0;i<rank;i++){RefProto dim={0};ref_int(&dim,1,(uint64_t)dims[i]);ref_sub(&shape,1,dim);}
 ref_int(&tensor,1,1);ref_sub(&tensor,2,shape);ref_sub(&type,1,tensor);
 ref_text(&v,1,name);ref_sub(&v,2,type);return v;
}
static RefProto ref_model(void){
 RefProto model={0},graph={0},opset={0};int64_t a[]={2,3},b[]={3,2},bias[]={2},z[]={2,2};
 ref_sub(&graph,1,ref_node("MatMul","a","b","p"));ref_sub(&graph,1,ref_node("Add","p","bias","q"));
 ref_sub(&graph,1,ref_node("Mul","q","scale","s"));ref_sub(&graph,1,ref_node("Relu","s",NULL,"z"));
 ref_text(&graph,2,"native_prepared_reference");ref_sub(&graph,11,ref_info("a",a,2));ref_sub(&graph,11,ref_info("b",b,2));
 ref_sub(&graph,11,ref_info("bias",bias,1));ref_sub(&graph,11,ref_info("scale",NULL,0));ref_sub(&graph,12,ref_info("z",z,2));
 ref_int(&model,1,9);ref_int(&opset,2,13);ref_sub(&model,7,graph);ref_sub(&model,8,opset);return model;
}
static const OrtApi *ref_api=NULL;
static OrtEnv *ref_env=NULL;
static OrtSessionOptions *ref_options=NULL;
static OrtSession *ref_session=NULL;
static OrtAllocator *ref_allocator=NULL;
static void ref_ok(OrtStatus *s){if(s){fprintf(stderr,"ORT: %s\n",ref_api->GetErrorMessage(s));ref_api->ReleaseStatus(s);abort();}}
static void ref_open(void){
 const OrtApiBase *base=OrtGetApiBase();ref_api=base->GetApi(ORT_API_VERSION);assert(ref_api);
 ref_ok(ref_api->CreateEnv(ORT_LOGGING_LEVEL_WARNING,"prepared_ref",&ref_env));ref_ok(ref_api->CreateSessionOptions(&ref_options));
 ref_ok(ref_api->SetIntraOpNumThreads(ref_options,1));ref_ok(ref_api->SetInterOpNumThreads(ref_options,1));
 ref_ok(ref_api->SetSessionGraphOptimizationLevel(ref_options,ORT_DISABLE_ALL));RefProto model=ref_model();
 ref_ok(ref_api->CreateSessionFromArray(ref_env,model.bytes,model.n,ref_options,&ref_session));
 ref_ok(ref_api->GetAllocatorWithDefaultOptions(&ref_allocator));
 printf("ORT reference %s optimization disabled\n",base->GetVersionString());
}
static void ref_compare(const float *a,const float *bias,const float *actual){
 const float b[]={2,-1,0,3,-2,1},scale[]={-1.5f};const float *data[]={a,b,bias,scale};
 const char *names[]={"a","b","bias","scale"},*out_names[]={"z"};
 int64_t da[]={2,3},db[]={3,2},dc[]={2},scalar_dummy[]={0};
 const int64_t *dims[]={da,db,dc,scalar_dummy};size_t ranks[]={2,2,1,0},counts[]={6,6,2,1};
 OrtValue *inputs[4]={0},*out[1]={0};
 for(size_t i=0;i<4;i++){
  void *ptr=NULL;ref_ok(ref_api->CreateTensorAsOrtValue(ref_allocator,dims[i],ranks[i],ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&inputs[i]));
  ref_ok(ref_api->GetTensorMutableData(inputs[i],&ptr));memcpy(ptr,data[i],counts[i]*sizeof(float));
 }
 const OrtValue *in[]={inputs[0],inputs[1],inputs[2],inputs[3]};
 ref_ok(ref_api->Run(ref_session,NULL,names,in,4,out_names,1,out));
 OrtTensorTypeAndShapeInfo *info=NULL;size_t count=0;void *ptr=NULL;
 ref_ok(ref_api->GetTensorTypeAndShape(out[0],&info));ref_ok(ref_api->GetTensorShapeElementCount(info,&count));assert(count==4);
 ref_ok(ref_api->GetTensorMutableData(out[0],&ptr));assert(!memcmp(ptr,actual,4*sizeof(float)));
 ref_api->ReleaseTensorTypeAndShapeInfo(info);ref_api->ReleaseValue(out[0]);
 for(size_t i=0;i<4;i++)ref_api->ReleaseValue(inputs[i]);
}
static void ref_close(void){
 ref_api->ReleaseSession(ref_session);ref_api->ReleaseSessionOptions(ref_options);ref_api->ReleaseEnv(ref_env);
 puts("ORT/native prepared C same-input exact outputs=12 PASS");
}
#endif
