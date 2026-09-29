/*
 * idx2bin.c -- 把 MNIST 官方 IDX 文件转换成 Ctorch 用的单文件二进制格式 (v1)
 * ============================================================================
 *
 * 输入：MNIST 官方 IDX 文件，可以是 .gz 压缩的，也可以是已经解压的裸 IDX。
 *       不传位置参数时默认在当前目录找官方那四个文件名。
 * 输出：mnist-uint8.bin -- 见 mnist_bin.h 中的格式说明。
 *
 * 设计取向
 *  --------
 *  - 直接吃 .gz（编译器链接了 zlib 时）。省掉手工解压这一步，一条命令到位。
 *  - 不做整体缓冲：按 block、按 chunk 流式搬运，峰值内存只有几百 KB，
 *    50 MB 的输入不会把内存顶起来。
 *  - 生成方 #include "mnist_bin.h"，与读取方共用同一份 struct 定义，
 *    结构体一旦改动两边会同时编译失败，格式不会悄悄漂移。
 *  - 落盘后再整体读回来跑一遍 mnist_bin_check，并抽查标签分布与对齐。
 *
 * 构建
 * ----
 *   gcc -O2 -Wall -Wextra -std=c11 idx2bin.c -o idx2bin -lz
 *   （没有 zlib 就加 -DMNIST_BIN_NO_ZLIB 并去掉 -lz，届时需先自行解压 .gz）
 *
 * 用法
 * ----
 *   ./idx2bin                      # 用当前目录的四个官方文件
 *   ./idx2bin --help
 *   ./idx2bin --force              # 允许覆盖已存在的输出
 *   ./idx2bin a.gz b.gz c.gz d.gz out.bin
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "mnist_bin.h"

#if defined(_MSC_VER)
#  define IDX_FSEEK64 _fseeki64
#  define IDX_FTELL64 _ftelli64
#else
#  define IDX_FSEEK64 fseeko
#  define IDX_FTELL64 ftello
#endif

#define IDX_MAGIC_IMAGES 0x00000803u
#define IDX_MAGIC_LABELS 0x00000801u

#define CHUNK      (1u << 16)   /* 落盘时的拷贝块大小 */
#define GZ_IN_BUF  (1u << 16)   /* zlib 压缩输入缓冲 */
#define STREAM_BUF (1u << 20)   /* stdio 缓冲 */

#ifndef IDX_HAVE_ZLIB
#  if defined(MNIST_BIN_NO_ZLIB)
#    define IDX_HAVE_ZLIB 0
#  elif defined(_MSC_VER)
#    define IDX_HAVE_ZLIB 0
#  else
#    define IDX_HAVE_ZLIB 1
#  endif
#endif

#if IDX_HAVE_ZLIB
#  include <zlib.h>
#endif

/* ------------------------------------------------------------------------ */

static void die(const char *msg)
{
    fprintf(stderr, "[error] %s\n", msg);
    exit(1);
}

static void *xmalloc(size_t n)
{
    void *p = malloc(n ? n : 1);
    if (!p) {
        fprintf(stderr, "[error] out of memory (%zu bytes)\n", n);
        exit(1);
    }
    return p;
}

static int has_suffix(const char *s, const char *suf)
{
    size_t ls = strlen(s), lf = strlen(suf);
    return ls >= lf && strcmp(s + ls - lf, suf) == 0;
}

static uint32_t be32(const uint8_t *p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8)  |  (uint32_t)p[3];
}

static long long file_size(FILE *f)
{
    long long end;
    if (IDX_FSEEK64(f, 0, SEEK_END) != 0) die("fseek(SEEK_END) failed");
    end = (long long)IDX_FTELL64(f);
    if (IDX_FSEEK64(f, 0, SEEK_SET) != 0) die("fseek(SEEK_SET) failed");
    return end;
}

/* 把一个文件整体读进内存。上限 512 MB，超过说明输入不对。 */
static uint8_t *slurp(const char *path, size_t *out_len)
{
    FILE *f = fopen(path, "rb");
    long long sz;
    uint8_t *buf;

    if (!f) {
        fprintf(stderr, "[error] cannot open '%s'\n", path);
        exit(1);
    }
    sz = file_size(f);
    if (sz <= 0) { fclose(f); die("input file is empty"); }
    if (sz > (long long)(512u << 20)) { fclose(f); die("input file unreasonably large"); }

    buf = (uint8_t *)xmalloc((size_t)sz);
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        fclose(f);
        die("short read");
    }
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

/* 若路径以 .gz 结尾则用 zlib 解压到内存，否则直接读。
 *
 * 注意这里刻意把「压缩输入缓冲」和「解压输出缓冲」分开：绝不能把压缩数据读进
 * 输出缓冲的尾部再用同一块内存当 inflate 的输出窗口，那样解压结果会覆盖尚未
 * 消费的压缩输入。 */
static uint8_t *read_maybe_gz(const char *path, size_t *out_len)
{
    if (!has_suffix(path, ".gz"))
        return slurp(path, out_len);

#if IDX_HAVE_ZLIB
    {
        FILE *f = fopen(path, "rb");
        uint8_t *in;
        uint8_t *out;
        size_t out_cap = 1u << 20;
        size_t out_len_acc = 0;
        int rc = Z_OK;
        z_stream zs;

        if (!f) {
            fprintf(stderr, "[error] cannot open '%s'\n", path);
            exit(1);
        }
        in  = (uint8_t *)xmalloc(GZ_IN_BUF);
        out = (uint8_t *)xmalloc(out_cap);

        memset(&zs, 0, sizeof zs);
        if (inflateInit2(&zs, 15 + 32) != Z_OK) { /* 15+32: 自动识别 gzip/zlib 头 */
            fclose(f); free(in); free(out); die("inflateInit2 failed");
        }

        for (;;) {
            size_t got = fread(in, 1, GZ_IN_BUF, f);
            if (got == 0) { rc = Z_BUF_ERROR; break; }   /* 压缩流提前结束 */
            zs.next_in  = in;
            zs.avail_in = (uInt)got;

            while (zs.avail_in > 0) {
                if (out_len_acc == out_cap) {
                    size_t ncap = out_cap * 2;
                    uint8_t *nb;
                    if (ncap > (512u << 20)) {
                        inflateEnd(&zs); fclose(f); free(in); free(out);
                        die("decompressed data too large");
                    }
                    nb = (uint8_t *)realloc(out, ncap);
                    if (!nb) {
                        inflateEnd(&zs); fclose(f); free(in); free(out);
                        die("out of memory during inflate");
                    }
                    out = nb;
                    out_cap = ncap;
                }
                zs.next_out  = out + out_len_acc;
                zs.avail_out = (uInt)(out_cap - out_len_acc);

                rc = inflate(&zs, Z_NO_FLUSH);
                out_len_acc = out_cap - zs.avail_out;

                if (rc == Z_STREAM_END) break;
                if (rc != Z_OK) {
                    inflateEnd(&zs); fclose(f); free(in); free(out);
                    fprintf(stderr, "[error] inflate failed on '%s' (zlib code %d)\n", path, rc);
                    exit(1);
                }
                /* rc == Z_OK 且 avail_out 用尽时，下一轮循环会扩容后再来 */
            }
            if (rc == Z_STREAM_END) break;
        }

        inflateEnd(&zs);
        fclose(f);
        free(in);

        if (rc != Z_STREAM_END) {
            free(out);
            fprintf(stderr, "[error] '%s': gzip stream ended prematurely\n", path);
            exit(1);
        }
        *out_len = out_len_acc;
        return out;
    }
#else
    fprintf(stderr,
            "[error] '%s' is gzip-compressed but this build has no zlib support.\n"
            "        Rebuild with zlib (-lz), or decompress it first, e.g.:\n"
            "          gzip -dc %s > %.*s\n",
            path, path, (int)(strlen(path) - 3), path);
    exit(1);
#endif
}

/* ------------------------------------------------------------------------ */
/* IDX 解析                                                                  */
/* ------------------------------------------------------------------------ */

/* 两个结构都持有整个解压缓冲区的所有权（base），数据从 base+header 开始。
 * 调用方 free(base) 即可。 */
typedef struct {
    uint32_t n, rows, cols;
    uint8_t *base;
    const uint8_t *px;   /* 指向 base + 16 */
} IdxImages;

typedef struct {
    uint32_t n;
    uint8_t *base;
    const uint8_t *lab;  /* 指向 base + 8 */
} IdxLabels;

static void idx_parse_images(const char *path, IdxImages *out)
{
    size_t len = 0;
    uint8_t *b = read_maybe_gz(path, &len);
    uint32_t magic, n, rows, cols;
    uint64_t need;

    if (len < 16) { free(b); die("image IDX file too small"); }
    magic = be32(b);
    if (magic != IDX_MAGIC_IMAGES) {
        fprintf(stderr, "[error] %s: bad IDX magic 0x%08X (expected 0x%08X for images)\n",
                path, (unsigned)magic, IDX_MAGIC_IMAGES);
        exit(1);
    }
    n    = be32(b + 4);
    rows = be32(b + 8);
    cols = be32(b + 12);

    /* 先把维度限制在合理范围，避免 need 计算在 32 位下溢出 */
    if (n == 0 || rows == 0 || cols == 0) { free(b); die("image IDX has a zero dimension"); }
    if (n > 100000000u || rows > 4096u || cols > 4096u) { free(b); die("image IDX dimensions look wrong"); }

    need = 16ull + (uint64_t)n * rows * cols;
    if (need != (uint64_t)len) {
        fprintf(stderr, "[error] %s: size mismatch (header implies %llu bytes, file has %zu)\n",
                path, (unsigned long long)need, len);
        exit(1);
    }

    out->n = n;
    out->rows = rows;
    out->cols = cols;
    out->base = b;
    out->px = b + 16;

    printf("  %-36s %6u images  %ux%u  (%.1f MB)\n", path, n, rows, cols,
           (double)((uint64_t)n * rows * cols) / 1048576.0);
}

static void idx_parse_labels(const char *path, uint32_t expect_n, IdxLabels *out)
{
    size_t len = 0;
    uint8_t *b = read_maybe_gz(path, &len);
    uint32_t magic, n;
    uint64_t need;

    if (len < 8) { free(b); die("label IDX file too small"); }
    magic = be32(b);
    if (magic != IDX_MAGIC_LABELS) {
        fprintf(stderr, "[error] %s: bad IDX magic 0x%08X (expected 0x%08X for labels)\n",
                path, (unsigned)magic, IDX_MAGIC_LABELS);
        exit(1);
    }
    n = be32(b + 4);
    need = 8ull + (uint64_t)n;
    if (need != (uint64_t)len) {
        fprintf(stderr, "[error] %s: size mismatch (header implies %llu bytes, file has %zu)\n",
                path, (unsigned long long)need, len);
        exit(1);
    }
    if (n != expect_n) {
        fprintf(stderr, "[error] %s: label count %u != image count %u\n", path, n, expect_n);
        exit(1);
    }

    out->n = n;
    out->base = b;
    out->lab = b + 8;
}

/* ------------------------------------------------------------------------ */

static void write_header(FILE *f, const MNISTBinHeader *h)
{
    if (IDX_FSEEK64(f, 0, SEEK_SET) != 0) die("fseek to header failed");
    if (fwrite(h, sizeof *h, 1, f) != 1) die("failed to write header");
}

int main(int argc, char **argv)
{
    const char *dimg = "train-images-idx3-ubyte.gz";
    const char *dlab = "train-labels-idx1-ubyte.gz";
    const char *timg = "t10k-images-idx3-ubyte.gz";
    const char *tlab = "t10k-labels-idx1-ubyte.gz";
    const char *out_path = "mnist-uint8.bin";
    int force = 0;
    int argi = 1;

    for (; argi < argc; ++argi) {
        if (strcmp(argv[argi], "--help") == 0 || strcmp(argv[argi], "-h") == 0) {
            printf("usage: idx2bin [--force] [train-images train-labels test-images test-labels [output.bin]]\n"
                   "\n"
                   "Inputs may be .gz (requires zlib) or already-decompressed raw IDX.\n"
                   "With no positional arguments the four official MNIST filenames in the\n"
                   "current directory are used and the output is mnist-uint8.bin.\n");
            return 0;
        }
        if (strcmp(argv[argi], "--force") == 0) { force = 1; continue; }
        if (argv[argi][0] == '-') {
            fprintf(stderr, "[error] unknown option '%s'\n", argv[argi]);
            return 2;
        }
        break;
    }
    if (argc - argi == 5) {
        dimg = argv[argi]; dlab = argv[argi + 1];
        timg = argv[argi + 2]; tlab = argv[argi + 3];
        out_path = argv[argi + 4];
    } else if (argc - argi != 0) {
        fprintf(stderr, "[error] expected 0 or 5 positional arguments, got %d (try --help)\n",
                argc - argi);
        return 2;
    }

    if (!force) {
        FILE *probe = fopen(out_path, "rb");
        if (probe) {
            fclose(probe);
            fprintf(stderr, "[error] '%s' already exists; pass --force to overwrite\n", out_path);
            return 1;
        }
    }

    printf("idx2bin: MNIST IDX -> %s v%u binary\n", MNIST_BIN_MAGIC_STR, (unsigned)MNIST_BIN_VERSION);
    printf("reading inputs:\n");

    {
        IdxImages ti, xi;
        IdxLabels tl, xl;
        FILE *out;
        MNISTBinHeader h;
        uint64_t expected_total;

        memset(&h, 0, sizeof h);
        memset(&ti, 0, sizeof ti); memset(&xi, 0, sizeof xi);
        memset(&tl, 0, sizeof tl); memset(&xl, 0, sizeof xl);

        idx_parse_images(dimg, &ti);
        idx_parse_labels(dlab, ti.n, &tl);
        idx_parse_images(timg, &xi);
        idx_parse_labels(tlab, xi.n, &xl);

        if (ti.rows != xi.rows || ti.cols != xi.cols)
            die("train/test image geometry differs");
        if (ti.rows != MNIST_BIN_ROWS || ti.cols != MNIST_BIN_COLS)
            fprintf(stderr, "[warn] geometry is %ux%u, not the usual 28x28\n", ti.rows, ti.cols);
        if (ti.n != MNIST_BIN_N_TRAIN || xi.n != MNIST_BIN_N_TEST)
            fprintf(stderr, "[warn] split sizes are %u/%u, not the usual 60000/10000\n", ti.n, xi.n);

        /* 标签合法性 + 直方图，作为搬运正确的旁证 */
        {
            uint32_t hist[256];
            uint32_t k, sum = 0;
            int c, bad = 0;

            memset(hist, 0, sizeof hist);
            for (k = 0; k < tl.n; ++k) { hist[tl.lab[k]]++; if (tl.lab[k] >= MNIST_BIN_CLASSES) bad = 1; }
            for (k = 0; k < xl.n; ++k) { hist[xl.lab[k]]++; if (xl.lab[k] >= MNIST_BIN_CLASSES) bad = 1; }
            if (bad) { fprintf(stderr, "[error] found a label >= %u\n", (unsigned)MNIST_BIN_CLASSES); return 1; }

            printf("  label histogram: ");
            for (c = 0; c < 10; ++c) { printf("%u ", hist[c]); sum += hist[c]; }
            printf(" (sum %u, expected %u)\n", sum, ti.n + xi.n);
        }

        /* 四个 block 的偏移与长度先算好，尾块写完再回填头部 */
        h.off_train_px = MNIST_BIN_HEADER_SIZE;
        h.n_train_px   = (uint32_t)((uint64_t)ti.n * ti.rows * ti.cols);
        h.off_test_px  = h.off_train_px + h.n_train_px;
        h.n_test_px    = (uint32_t)((uint64_t)xi.n * xi.rows * xi.cols);
        h.off_train_y  = h.off_test_px + h.n_test_px;
        h.n_train_y    = tl.n;
        h.off_test_y   = h.off_train_y + h.n_train_y;
        h.n_test_y     = xl.n;
        expected_total = h.off_test_y + h.n_test_y;

        h.magic       = MNIST_BIN_MAGIC;
        h.version     = MNIST_BIN_VERSION;
        h.px_count    = h.n_train_px + h.n_test_px;
        h.label_count = h.n_train_y + h.n_test_y;
        h.rows        = ti.rows;
        h.cols        = ti.cols;
        h.classes     = MNIST_BIN_CLASSES;
        h.reserved    = 0;

        out = fopen(out_path, "wb");
        if (!out) {
            fprintf(stderr, "[error] cannot create '%s'\n", out_path);
            return 1;
        }
        (void)setvbuf(out, NULL, _IOFBF, STREAM_BUF);

        /* 先占住头部位置，所有字段已就绪时再回填 */
        if (fwrite(&h, sizeof h, 1, out) != 1) die("failed to reserve header");

        printf("writing '%s':\n", out_path);
        {
            struct { const uint8_t *src; size_t n; const char *what; uint64_t off; } blocks[4];
            uint8_t *copy;
            int b;

            blocks[0].src = ti.px;      blocks[0].n = h.n_train_px; blocks[0].what = "train pixels"; blocks[0].off = h.off_train_px;
            blocks[1].src = xi.px;      blocks[1].n = h.n_test_px;  blocks[1].what = "test pixels";  blocks[1].off = h.off_test_px;
            blocks[2].src = tl.lab;     blocks[2].n = h.n_train_y;  blocks[2].what = "train labels"; blocks[2].off = h.off_train_y;
            blocks[3].src = xl.lab;     blocks[3].n = h.n_test_y;   blocks[3].what = "test labels";  blocks[3].off = h.off_test_y;

            copy = (uint8_t *)xmalloc(CHUNK);
            for (b = 0; b < 4; ++b) {
                const uint8_t *p = blocks[b].src;
                size_t remaining = blocks[b].n;
                uint64_t written = 0;
                while (remaining > 0) {
                    size_t take = remaining < CHUNK ? remaining : CHUNK;
                    memcpy(copy, p, take);
                    if (fwrite(copy, 1, take, out) != take) {
                        fprintf(stderr, "[error] write failed on %s\n", blocks[b].what);
                        return 1;
                    }
                    p += take; written += take; remaining -= take;
                }
                printf("  %-13s %10zu bytes   offset %llu  ..  %llu\n",
                       blocks[b].what, blocks[b].n,
                       (unsigned long long)blocks[b].off,
                       (unsigned long long)(blocks[b].off + written));
            }
            free(copy);
        }

        if ((uint64_t)IDX_FTELL64(out) != expected_total)
            die("internal error: bytes written != computed total");

        write_header(out, &h);
        if (fflush(out) != 0) die("fflush failed");
        if (fclose(out) != 0) die("fclose failed");

        printf("done: %llu bytes total\n", (unsigned long long)expected_total);

        free(ti.base); free(xi.base); free(tl.base); free(xl.base);
    }

    /* 落盘后整体读回来，跑一遍读取方会用的那个校验函数 */
    {
        FILE *f = fopen(out_path, "rb");
        long long sz;
        uint8_t *buf;
        const MNISTBinHeader *h = NULL;
        char err[160];
        int rc;

        if (!f) die("cannot reopen output for verification");
        sz = file_size(f);
        buf = (uint8_t *)xmalloc((size_t)sz);
        if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) die("short read on verify");
        fclose(f);

        rc = mnist_bin_check(buf, (size_t)sz, &h, err, sizeof err);
        if (rc != 0) {
            fprintf(stderr, "[error] self-verify failed: %s (code %d)\n", err, rc);
            return 1;
        }
        printf("self-verify: OK  (%s, %u train / %u test, %ux%u, %u classes)\n",
               MNIST_BIN_MAGIC_STR, h->n_train_y, h->n_test_y, h->rows, h->cols, h->classes);

        {
            const uint8_t *px = MNIST_BIN_TRAIN_PX(buf, h);
            size_t stride = (size_t)h->rows * h->cols;
            uintptr_t a = (uintptr_t)(px + (size_t)1000 * stride);
            printf("alignment:   sample #1000 at base+%llu, 16B-aligned = %s\n",
                   (unsigned long long)(a - (uintptr_t)buf), (a % 16 == 0) ? "yes" : "NO");
            printf("sample #0:   first px = %u, label = %u\n",
                   (unsigned)px[0], (unsigned)MNIST_BIN_TRAIN_Y(buf, h)[0]);
        }
        free(buf);
    }
    return 0;
}
