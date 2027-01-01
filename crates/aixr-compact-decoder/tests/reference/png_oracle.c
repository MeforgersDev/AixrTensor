/* Independent libpng decoder for sample-space RGB8 reference output.
 * Compositing is explicit mathematical arithmetic, no gamma conversion. */
#include <png.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    FILE *f=fopen(argv[1],"rb"), *o=fopen(argv[2],"wb");
    if (!f || !o) return 3;
    png_structp p=png_create_read_struct(PNG_LIBPNG_VER_STRING,NULL,NULL,NULL);
    png_infop info=p?png_create_info_struct(p):NULL;
    if (!p || !info || setjmp(png_jmpbuf(p))) return 4;
    png_init_io(p,f);
    png_read_info(p,info);
    png_uint_32 w,h;
    int depth,color,interlace,comp,filter;
    if (!png_get_IHDR(p,info,&w,&h,&depth,&color,&interlace,&comp,&filter)) return 5;
    if (!w || !h || w>8192 || h>8192) return 6;
    int alpha=(color & PNG_COLOR_MASK_ALPHA) || png_get_valid(p,info,PNG_INFO_tRNS);
    png_set_expand(p);
    png_set_gray_to_rgb(p);
    if(!alpha) png_set_add_alpha(p,depth==16?65535:255,PNG_FILLER_AFTER);
    png_set_interlace_handling(p);
    png_read_update_info(p,info);
    depth=png_get_bit_depth(p,info);
    if ((depth!=8 && depth!=16) || png_get_channels(p,info)!=4) return 7;
    size_t row=png_get_rowbytes(p,info);
    if(row != (size_t)w*4*(depth/8)) return 8;
    png_bytep raw=malloc(row*h);
    png_bytep *rows=malloc(h*sizeof(*rows));
    if (!raw||!rows) return 9;
    for (size_t y=0;y<h;y++) rows[y]=raw+y*row;
    png_read_image(p,rows);
    png_read_end(p,info);
    for (size_t i=0;i<(size_t)w*h;i++){
        unsigned c[4];
        for(int j=0;j<4;j++){
            size_t k=(i*4+j)*(depth/8);
            c[j]=depth==16?(256u*raw[k]+raw[k+1]):raw[k];
        }
        double max=depth==16?65535.0:255.0;
        double a=c[3]/max;
        for(int j=0;j<3;j++){
            unsigned char rgb=(unsigned char)floor((c[j]/max*a+1.0-a)*255.0+0.5);
            if(fputc(rgb,o)==EOF) return 10;
        }
    }
    printf("%u\t%u\n",w,h);
    free(rows);free(raw);
    png_destroy_read_struct(&p,&info,NULL);
    fclose(f);if(fclose(o)) return 11;
    return 0;
}
