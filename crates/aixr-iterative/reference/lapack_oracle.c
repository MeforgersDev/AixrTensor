/* Optional test oracle, never linked into the Rust library.
 * Input: n, n*n row-major symmetric entries, n RHS entries.
 * Output: n ascending eigenvalues and n solution entries.
 */
#include <stdio.h>
#include <stdlib.h>
extern void dsyev_(char*,char*,int*,double*,int*,double*,double*,int*,int*);
extern void dgesv_(int*,int*,double*,int*,int*,double*,int*,int*);
int main(void){
    int n;if(scanf("%d",&n)!=1||n<1||n>256)return 1;
    double *a=calloc((size_t)n*n,sizeof(double)),*b=calloc(n,sizeof(double));
    double *e=calloc(n,sizeof(double)),*u=calloc((size_t)n*n,sizeof(double));
    int *p=calloc(n,sizeof(int));
    if(!a||!b||!e||!u||!p)return 2;
    for(int i=0;i<n;i++)for(int j=0;j<n;j++){
        if(scanf("%lf",&a[j*n+i])!=1)return 3;
        u[j*n+i]=a[j*n+i];
    }
    for(int i=0;i<n;i++)if(scanf("%lf",&b[i])!=1)return 4;
    char job='N',up='U';int info=0,lwork=-1;double query=0;
    dsyev_(&job,&up,&n,a,&n,e,&query,&lwork,&info);
    if(info!=0)return 5;
    lwork=(int)query;
    double *work=calloc(lwork,sizeof(double));if(!work)return 6;
    dsyev_(&job,&up,&n,a,&n,e,work,&lwork,&info);
    if(info!=0)return 7;
    int one=1;dgesv_(&n,&one,u,&n,p,b,&n,&info);
    if(info!=0)return 8;
    for(int i=0;i<n;i++)printf("%.17g\n",e[i]);
    for(int i=0;i<n;i++)printf("%.17g\n",b[i]);
    free(a);free(b);free(e);free(u);free(p);free(work);return 0;
}
