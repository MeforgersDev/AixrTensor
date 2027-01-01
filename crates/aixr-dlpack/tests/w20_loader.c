#ifndef _WIN32
#define _GNU_SOURCE
#endif
#include "aixr_dlpack.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
typedef HMODULE Module;
typedef FARPROC Symbol;
static Module open_module(const char *path){return LoadLibraryA(path);}
static Symbol symbol(Module m,const char *name){return GetProcAddress(m,name);}
static void close_module(Module m){assert(FreeLibrary(m));}
#else
#include <dlfcn.h>
#include <pthread.h>
typedef void *Module;
typedef void *Symbol;
static Module open_module(const char *path){return dlopen(path,RTLD_NOW|RTLD_LOCAL);}
static Symbol symbol(Module m,const char *name){return dlsym(m,name);}
static void close_module(Module m){assert(dlclose(m)==0);}
#endif
typedef int32_t (*Init)(uint32_t);
typedef int (*Alloc)(DLTensor*,DLManagedTensorVersioned**,void*,void(*)(void*,const char*,const char*));
typedef int32_t (*Import)(DLManagedTensorVersioned**,int32_t,aixr_dlpack_tensor_t*);
typedef int32_t (*Release)(aixr_dlpack_tensor_t);
typedef int32_t (*Read)(aixr_dlpack_tensor_t,int64_t*,size_t,size_t*);
typedef int32_t (*Adopt)(DLManagedTensorVersioned**,size_t,aixr_dlpack_tensor_t*);
typedef int32_t (*Version)(aixr_dlpack_tensor_t,uint64_t*);
typedef int32_t (*Prepare)(uint32_t,const aixr_dlpack_port_arg_t*,size_t,const aixr_dlpack_output_port_t*,aixr_dlpack_tensor_t*);
typedef int32_t (*Wait)(aixr_dlpack_tensor_t,uint32_t,aixr_dlpack_request_info_t*);
typedef struct {Module module;uint32_t epoch;aixr_dlpack_tensor_t stale[3],fresh[3];} Instance;
#define RESOLVE(name, type, dest) do{Symbol raw=symbol(in->module,name);assert(raw);_Static_assert(sizeof(raw)==sizeof(type),"symbol pointer size");memcpy(&(dest),&raw,sizeof(dest));}while(0)
static void run(Instance *in){
    Init init=NULL;Alloc alloc=NULL;Import import=NULL;Release release=NULL;Read read=NULL;
    Adopt adopt=NULL;Version version=NULL;Release unbind=NULL, cancel=NULL, req_release=NULL;
    Prepare prepare=NULL;Wait wait=NULL;
    RESOLVE("aixr_dlpack_initialize_epoch",Init,init);
    RESOLVE("aixr_dlpack_allocate_managed",Alloc,alloc);
    RESOLVE("aixr_dlpack_import_self_allocated",Import,import);
    RESOLVE("aixr_dlpack_tensor_release",Release,release);
    RESOLVE("aixr_dlpack_tensor_read_i64",Read,read);
    RESOLVE("aixr_dlpack_retained_adopt",Adopt,adopt);RESOLVE("aixr_dlpack_retained_version",Version,version);
    RESOLVE("aixr_dlpack_retained_release",Release,unbind);RESOLVE("aixr_dlpack_request_prepare",Prepare,prepare);
    RESOLVE("aixr_dlpack_request_cancel",Release,cancel);RESOLVE("aixr_dlpack_request_release",Release,req_release);
    RESOLVE("aixr_dlpack_request_wait",Wait,wait);
    assert(init(in->epoch)==0);
    int64_t dims[]={3},stride[]={1},expected[]={INT64_MIN,INT64_C(9007199254740993),INT64_MAX};
    DLTensor prototype={NULL,{kDLCPU,0},1,{kDLInt,64,1},dims,stride,0};
    DLManagedTensorVersioned *ptr=NULL;assert(alloc(&prototype,&ptr,NULL,NULL)==0 && ptr);
    memcpy(ptr->dl_tensor.data,expected,sizeof(expected));
    assert(import(&ptr,AIXR_DL_COPY,&in->fresh[0])==0 && !ptr);
    assert(init(in->epoch+1)==AIXR_DL_HANDLE);
    if(in->stale[0].token){
        size_t n=0;int64_t got[3]={0};
        assert(in->stale[0].token!=in->fresh[0].token);
        assert(read(in->stale[0],got,3,&n)==AIXR_DL_HANDLE);
        assert(release(in->stale[0])==AIXR_DL_HANDLE);
    }
    size_t n=0;int64_t got[3];assert(read(in->fresh[0],got,3,&n)==0 && n==3);
    assert(memcmp(got,expected,sizeof(got))==0);
    assert(alloc(&prototype,&ptr,NULL,NULL)==0 && ptr);
    assert(adopt(&ptr,sizeof(expected),&in->fresh[1])==0 && !ptr);
    size_t shape[]={3};uint8_t mask[]={0,0,0};
    aixr_dlpack_port_arg_t ports[4]={{0,0,{AIXR_DL_ARG_TENSOR,0,in->fresh[0].token,NULL,0}},
      {1,0,{AIXR_DL_ARG_I64,0,1,NULL,0}},{2,0,{AIXR_DL_ARG_I64,0,0,NULL,0}},{3,0,{AIXR_DL_ARG_BYTES,0,0,mask,3}}};
    aixr_dlpack_output_port_t target={in->fresh[1],1,shape,stride,1,0};
    assert(prepare(1,ports,4,&target,&in->fresh[2])==0);
    if(in->stale[1].token){
        uint64_t v=0;aixr_dlpack_request_info_t info={0};
        assert(in->stale[1].token!=in->fresh[1].token && in->stale[2].token!=in->fresh[2].token);
        assert(version(in->stale[1],&v)==AIXR_DL_HANDLE && unbind(in->stale[1])==AIXR_DL_HANDLE);
        assert(wait(in->stale[2],0,&info)==AIXR_DL_HANDLE && req_release(in->stale[2])==AIXR_DL_HANDLE);
    }
    assert(cancel(in->fresh[2])==0 && req_release(in->fresh[2])==0);
    assert(unbind(in->fresh[1])==0);assert(release(in->fresh[0])==0);
}
#ifdef _WIN32
static DWORD WINAPI worker(LPVOID p){run(p);return 0;}
static void run_thread(Instance *in){HANDLE t=CreateThread(NULL,0,worker,in,0,NULL);assert(t);assert(WaitForSingleObject(t,INFINITE)==WAIT_OBJECT_0);assert(CloseHandle(t));}
#else
static void *worker(void *p){run(p);return NULL;}
static void run_thread(Instance *in){pthread_t t;assert(pthread_create(&t,NULL,worker,in)==0);assert(pthread_join(t,NULL)==0);}
#endif
int main(int argc,char **argv) {
    assert(argc==2);
    aixr_dlpack_tensor_t stale[3]={{0},{0},{0}};
    for(uint32_t epoch=1;epoch<=16;epoch++){
        Module module=open_module(argv[1]);assert(module);
        Instance in={0};in.module=module;in.epoch=epoch;memcpy(in.stale,stale,sizeof(stale));run_thread(&in);memcpy(stale,in.fresh,sizeof(stale));
        /* No function pointers or managed descriptors retained. */
#ifdef _WIN32
        assert(GetModuleHandleA(argv[1])==module);
#endif
        close_module(module);
#ifdef _WIN32
        assert(GetModuleHandleA(argv[1])==NULL);
#else
#ifdef RTLD_NOLOAD
        Module loaded=dlopen(argv[1],RTLD_NOLOAD|RTLD_NOW);
        assert(!loaded && "plugin was not genuinely unloaded");
#endif
#endif
    }
    puts("W20 native loader: 16 actual plugin load/unload epochs, 45 stale token read/release pairs across tensor/retained/request namespaces, 48 exact I64 values");
    return 0;
}
