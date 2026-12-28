// Minimal offline CLAP host for earshot-render (spec v0.4 section 4, phase 6). One thread does everything: it is
// the main thread and the audio thread (no thread-check extension is offered, so plugins cannot see otherwise).
// Float32 only, main audio ports only (other ports get silence), parameter events only (no notes, no modulation).
#pragma once
#include <stdbool.h>
#include <stdint.h>

typedef struct ec_lib ec_lib;
typedef struct ec_inst ec_inst;

/// One parameter change. time = sample offset inside the process call (or 0 for a flush).
typedef struct ec_event {
    uint32_t time;
    uint32_t param_id;
    double value;
} ec_event;

/// dlopen the bundle executable, find clap_entry, init it with the bundle path. NULL + err on failure.
ec_lib *ec_open(const char *executable, const char *bundle, char *err, int errlen);
int ec_plugin_count(ec_lib *lib);
/// Descriptor strings of plugin i (field: 0 id, 1 name, 2 vendor, 3 version); NULL if absent.
const char *ec_plugin_desc(ec_lib *lib, int i, int field);
const char *ec_clap_version(ec_lib *lib, char *buf, int buflen);

/// create_plugin + init. NULL + err on failure.
ec_inst *ec_create(ec_lib *lib, const char *plugin_id, char *err, int errlen);
void ec_destroy(ec_inst *inst);

/// Main audio port channel counts (-1: no audio-ports extension, -2: no main port in that direction).
int ec_main_channels(ec_inst *inst, bool is_input);

int ec_param_count(ec_inst *inst);
bool ec_param_info(ec_inst *inst, int index, uint32_t *id, char *name, int namelen, char *module, int modlen,
                   double *min, double *max, double *def, uint32_t *flags);
bool ec_param_value(ec_inst *inst, uint32_t id, double *value);
/// params.flush with these events (plugin inactive). Returns false if the plugin has no params.flush.
bool ec_flush(ec_inst *inst, const ec_event *ev, int n);

/// activate(rate, 1, max_frames) after checking the main ports carry `channels`. false + err on refusal.
bool ec_activate(ec_inst *inst, double rate, uint32_t max_frames, int channels, char *err, int errlen);
void ec_reset(ec_inst *inst);
/// One process call: in/out are `channels` planar float buffers of n frames. Returns the clap_process_status
/// (0 = CLAP_PROCESS_ERROR). Events must be sorted by time and inside [0, n).
int32_t ec_process(ec_inst *inst, float **in, float **out, uint32_t n, int64_t steady_time, const ec_event *ev,
                   int nev);

/// latency / tail in samples; -1 if the extension is absent. tail >= INT32_MAX means infinite.
int64_t ec_latency(ec_inst *inst);
int64_t ec_tail(ec_inst *inst);
/// Host requests seen so far (bit 0 restart, 1 process, 2 callback, 3 params flush, 4 params rescan,
/// 5 latency changed, 6 tail changed, 7 audio-ports rescan).
uint32_t ec_requests(ec_inst *inst);
