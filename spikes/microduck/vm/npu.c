/*
 * Stands in for Rockchip's librknnrt.so in the VM, which has no NPU: the same
 * seven functions (rknn_api.h 2.3.2), so mediad, duck-bench and services/vision
 * load their .rknn files as on the robot. The network itself runs on the host
 * (npu.py), which also keeps the NPU's time, so the VM's CPUs stay as free as
 * they are next to a real NPU.
 *
 * Protocol, little endian: connect; send u32 length + the .rknn; receive i32
 * status, then u32 height, width, channels, rows, columns. Per run: send h*w*c
 * bytes, receive rows*columns floats.
 */
#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0                 /* macOS (mirror.py); Python ignores the signal itself */
#endif
#ifndef SOCK_CLOEXEC
#define SOCK_CLOEXEC 0
#endif
#define EXPORT __attribute__((visibility("default")))
#define RKNN_ERR_FAIL (-1)
#define RKNN_ERR_DEVICE_UNAVAILABLE (-3)
#define RKNN_ERR_PARAM_INVALID (-5)

typedef uint64_t rknn_context;

typedef struct { uint32_t n_input, n_output; } io_num;
typedef struct {
	uint32_t index, n_dims, dims[16];
	char name[256];
	uint32_t n_elems, size, fmt, type, qnt_type;
	int8_t fl;
	int32_t zp;
	float scale;
	uint32_t w_stride, size_with_stride;
	uint8_t pass_through;
	uint32_t h_stride;
} tensor_attr;
typedef struct { uint32_t index; void *buf; uint32_t size; uint8_t pass_through; uint32_t type, fmt; } input_t;
typedef struct { uint8_t want_float, is_prealloc; uint32_t index; void *buf; uint32_t size; } output_t;
typedef struct { char api_version[256], drv_version[256]; } sdk_version;

_Static_assert(sizeof(tensor_attr) == 376, "rknn_tensor_attr");

struct model {
	int fd;
	uint32_t shape[5];                 /* height, width, channels, rows, columns */
	uint8_t *input;
	float *output;
};

static int send_all(int fd, const void *data, size_t n)
{
	for (const char *p = data; n;) {
		ssize_t k = send(fd, p, n, MSG_NOSIGNAL);
		if (k <= 0)
			return -1;
		p += k;
		n -= k;
	}
	return 0;
}

static int receive_all(int fd, void *data, size_t n)
{
	for (char *p = data; n;) {
		ssize_t k = recv(fd, p, n, 0);
		if (k <= 0)
			return -1;
		p += k;
		n -= k;
	}
	return 0;
}

static uint32_t in_size(const struct model *m) { return m->shape[0] * m->shape[1] * m->shape[2]; }
static uint32_t out_count(const struct model *m) { return m->shape[3] * m->shape[4]; }

EXPORT int rknn_destroy(rknn_context context)
{
	struct model *m = (struct model *)context;

	if (!m)
		return RKNN_ERR_PARAM_INVALID;
	close(m->fd);
	free(m->input);
	free(m->output);
	free(m);
	return 0;
}

EXPORT int rknn_init(rknn_context *context, void *data, uint32_t size, uint32_t flag, void *extend)
{
	struct sockaddr_in host = { .sin_family = AF_INET, .sin_port = htons(NPU_PORT) };
	int one = 1;
	int32_t status = RKNN_ERR_FAIL;
	struct model *m;

	(void)flag;
	(void)extend;
	if (!context || !data || !size)              /* size 0: a path, which nothing here uses */
		return RKNN_ERR_PARAM_INVALID;
	m = calloc(1, sizeof(*m));
	if (!m)
		return RKNN_ERR_FAIL;
	inet_pton(AF_INET, NPU_HOST, &host.sin_addr);
	m->fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
	if (m->fd < 0 || connect(m->fd, (struct sockaddr *)&host, sizeof(host))) {
		rknn_destroy((rknn_context)m);
		return RKNN_ERR_DEVICE_UNAVAILABLE;
	}
	setsockopt(m->fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
	if (send_all(m->fd, &size, 4) || send_all(m->fd, data, size) || receive_all(m->fd, &status, 4) || status ||
	    receive_all(m->fd, m->shape, sizeof(m->shape)) ||
	    !(m->input = malloc(in_size(m))) || !(m->output = malloc(4 * out_count(m)))) {
		rknn_destroy((rknn_context)m);
		return status ? status : RKNN_ERR_FAIL;
	}
	*context = (rknn_context)m;
	return 0;
}

EXPORT int rknn_query(rknn_context context, uint32_t command, void *info, uint32_t size)
{
	struct model *m = (struct model *)context;
	tensor_attr *attr = info;

	if (!m || !info)
		return RKNN_ERR_PARAM_INVALID;
	if (command == 0 && size >= sizeof(io_num)) {
		*(io_num *)info = (io_num){ 1, 1 };
		return 0;
	}
	if (command == 5 && size >= sizeof(sdk_version)) {
		memset(info, 0, sizeof(sdk_version));
		strcpy(((sdk_version *)info)->api_version, "2.3.2 (simulated)");
		strcpy(((sdk_version *)info)->drv_version, "0.9.8 (simulated)");
		return 0;
	}
	if ((command != 1 && command != 2) || size < sizeof(*attr) || attr->index)
		return RKNN_ERR_PARAM_INVALID;
	memset(attr, 0, sizeof(*attr));
	attr->type = 2;                              /* int8 */
	attr->qnt_type = 2;                          /* affine */
	attr->dims[0] = 1;
	if (command == 1) {
		attr->n_dims = 4;
		memcpy(attr->dims + 1, m->shape, 12);
		attr->n_elems = attr->size = in_size(m);
		attr->fmt = 1;                       /* NHWC */
		attr->scale = 1 / 255.f;
		attr->zp = -128;
		strcpy(attr->name, "images");
	} else {
		attr->n_dims = 3;
		memcpy(attr->dims + 1, m->shape + 3, 8);
		attr->n_elems = attr->size = out_count(m);
		attr->fmt = 3;                       /* undefined */
		strcpy(attr->name, "output0");
	}
	return 0;
}

EXPORT int rknn_inputs_set(rknn_context context, uint32_t n, input_t *in)
{
	struct model *m = (struct model *)context;

	/* what this runtime takes: one uint8 NHWC image */
	if (!m || n != 1 || !in || in->index || in->pass_through || in->type != 3 || in->fmt != 1 ||
	    in->size != in_size(m))
		return RKNN_ERR_PARAM_INVALID;
	memcpy(m->input, in->buf, in->size);
	return 0;
}

EXPORT int rknn_run(rknn_context context, void *extend)
{
	struct model *m = (struct model *)context;

	(void)extend;
	if (!m)
		return RKNN_ERR_PARAM_INVALID;
	if (send_all(m->fd, m->input, in_size(m)) || receive_all(m->fd, m->output, 4 * out_count(m)))
		return RKNN_ERR_DEVICE_UNAVAILABLE;
	return 0;
}

EXPORT int rknn_outputs_get(rknn_context context, uint32_t n, output_t *out, void *extend)
{
	struct model *m = (struct model *)context;
	uint32_t size;

	(void)extend;
	if (!m || n != 1 || !out || !out->want_float)
		return RKNN_ERR_PARAM_INVALID;
	size = 4 * out_count(m);
	if (out->is_prealloc) {
		if (out->size < size)
			return RKNN_ERR_PARAM_INVALID;
		memcpy(out->buf, m->output, size);
	} else {
		out->buf = m->output;                /* valid until the next run */
	}
	out->size = size;
	return 0;
}

EXPORT int rknn_outputs_release(rknn_context context, uint32_t n, output_t *out)
{
	(void)context;
	(void)n;
	(void)out;
	return 0;
}
