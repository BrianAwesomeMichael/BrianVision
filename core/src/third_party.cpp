// The one place the single-header libraries are compiled.

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image.h>
#include <stb_image_write.h>

// tinyexr decompresses with stb's zlib, so miniz isn't needed.
#define TINYEXR_USE_MINIZ 0
#define TINYEXR_USE_STB_ZLIB 1
#define TINYEXR_USE_THREAD 1 // big EXRs decode on several threads
#define TINYEXR_IMPLEMENTATION
#include <tinyexr.h>
