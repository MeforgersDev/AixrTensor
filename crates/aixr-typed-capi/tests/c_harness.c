#include "aixr_typed.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
#define OK(expr) assert((expr)==AIXR_TYPED_OK)
int main(void) {
    assert(aixr_typed_abi_version()==1);
    aixr_typed_context c={0}, other={0};
    aixr_typed_tensor a={0}, b={0}, out={0}, clone={0}, bools={0}, neg={0}, cast={0};
    OK(aixr_typed_context_create(1024,&c));
    OK(aixr_typed_context_create(1024,&other));
    const size_t shape[]={2,2}, scalar[]={1};
    int64_t av[]={INT64_C(9007199254740993),INT64_MAX,INT64_MIN,-42}, one=1, got[4]={0};
    size_t required=0;
    OK(aixr_typed_create(c,AIXR_TYPED_I64,shape,2,av,sizeof av,&a));
    av[0]=0;
    OK(aixr_typed_create(c,AIXR_TYPED_I64,scalar,1,&one,sizeof one,&b));
    OK(aixr_typed_read(c,a,AIXR_TYPED_I64,NULL,0,&required)); assert(required==32);
    assert(aixr_typed_read(c,a,AIXR_TYPED_I64,got,8,&required)==AIXR_TYPED_SMALL);
    assert(got[0]==0&&required==32);
    OK(aixr_typed_read(c,a,AIXR_TYPED_I64,got,sizeof got,&required));
    assert(got[0]==INT64_C(9007199254740993)&&got[1]==INT64_MAX&&got[2]==INT64_MIN);
    assert(aixr_typed_read(c,a,AIXR_TYPED_F64,got,sizeof got,&required)==AIXR_TYPED_DTYPE);
    assert(aixr_typed_cast(c,a,AIXR_TYPED_F64,AIXR_TYPED_CHECKED,&cast)==AIXR_TYPED_ARGUMENT);
    assert(cast.token==0);
    assert(aixr_typed_arithmetic(c,a,b,AIXR_TYPED_ADD,AIXR_TYPED_CHECKED,&out)==AIXR_TYPED_OVERFLOW);
    assert(out.token==0);
    OK(aixr_typed_arithmetic(c,a,b,AIXR_TYPED_ADD,AIXR_TYPED_SATURATING,&out));
    OK(aixr_typed_read(c,out,AIXR_TYPED_I64,got,sizeof got,&required));
    assert(got[0]==INT64_C(9007199254740994)&&got[1]==INT64_MAX&&got[2]==INT64_MIN+1&&got[3]==-41);
    OK(aixr_typed_release(c,out));
    OK(aixr_typed_arithmetic(c,a,b,AIXR_TYPED_ADD,AIXR_TYPED_WRAPPING,&out));
    OK(aixr_typed_read(c,out,AIXR_TYPED_I64,got,sizeof got,&required));
    assert(got[1]==INT64_MIN);
    OK(aixr_typed_compare(c,a,b,AIXR_TYPED_GT,&bools));
    uint8_t flags[4]={0};
    OK(aixr_typed_read(c,bools,AIXR_TYPED_BOOL,flags,sizeof flags,&required));
    assert(memcmp(flags,(uint8_t[]){1,1,0,0},4)==0);
    OK(aixr_typed_not(c,bools,&neg));
    OK(aixr_typed_read(c,neg,AIXR_TYPED_BOOL,flags,sizeof flags,&required));
    assert(memcmp(flags,(uint8_t[]){0,0,1,1},4)==0);
    OK(aixr_typed_cast(c,neg,AIXR_TYPED_U8,AIXR_TYPED_CHECKED,&cast));
    OK(aixr_typed_read(c,cast,AIXR_TYPED_U8,flags,sizeof flags,&required));
    assert(memcmp(flags,(uint8_t[]){0,0,1,1},4)==0);
    assert(aixr_typed_create(c,AIXR_TYPED_BOOL,scalar,1,(uint8_t[]){2},1,&clone)==AIXR_TYPED_ARGUMENT);
    assert(aixr_typed_retain(other,a,&clone)==AIXR_TYPED_HANDLE);
    OK(aixr_typed_retain(c,a,&clone));
    OK(aixr_typed_release(c,a));
    assert(aixr_typed_release(c,a)==AIXR_TYPED_HANDLE);
    OK(aixr_typed_read(c,clone,AIXR_TYPED_I64,got,sizeof got,&required));
    assert(got[0]==INT64_C(9007199254740993));
    aixr_typed_info_t info;
    OK(aixr_typed_info(c,clone,&info)); assert(info.dtype==AIXR_TYPED_I64&&info.rank==2&&info.elements==4&&info.bytes==32);
    size_t dims[2]={0};
    OK(aixr_typed_shape(c,clone,dims,2,&required)); assert(dims[0]==2&&dims[1]==2&&required==2);
    // Float native execution and exact narrowing.
    float f[]={1.5f,2.5f}, fr[2]; const size_t two[]={2};
    aixr_typed_tensor fa,fb;
    OK(aixr_typed_create(c,AIXR_TYPED_F32,two,1,f,sizeof f,&fa));
    OK(aixr_typed_arithmetic(c,fa,fa,AIXR_TYPED_ADD,AIXR_TYPED_CHECKED,&fb));
    OK(aixr_typed_read(c,fb,AIXR_TYPED_F32,fr,sizeof fr,&required)); assert(fr[0]==3&&fr[1]==5);
    aixr_typed_tensor ints;
    OK(aixr_typed_cast(c,fb,AIXR_TYPED_I32,AIXR_TYPED_CHECKED,&ints));
    int32_t ir[2]; OK(aixr_typed_read(c,ints,AIXR_TYPED_I32,ir,sizeof ir,&required)); assert(ir[0]==3&&ir[1]==5);
    aixr_typed_stats stats; OK(aixr_typed_context_stats(c,&stats)); assert(stats.handles==9);
    OK(aixr_typed_context_release(c));
    assert(aixr_typed_read(c,clone,AIXR_TYPED_I64,got,sizeof got,&required)==AIXR_TYPED_HANDLE);
    OK(aixr_typed_context_release(other));
    puts("typed ABI exact int64 > 2^53, overflow policies, boolean, float and ownership passed");
    return 0;
}
