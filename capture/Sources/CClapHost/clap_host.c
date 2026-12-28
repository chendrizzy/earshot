// Minimal offline CLAP host (see include/CClapHost.h). Headers: capture/Vendor/clap (CLAP 1.2.2, MIT).
#include "CClapHost.h"

#include <clap/clap.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct ec_lib {
    void *handle;
    const clap_plugin_entry_t *entry;
    const clap_plugin_factory_t *factory;
};

#define EC_MAX_PORTS 16

struct ec_inst {
    clap_host_t host;
    const clap_plugin_t *plugin;
    const clap_plugin_params_t *params;
    const clap_plugin_audio_ports_t *ports;
    const clap_plugin_latency_t *latency;
    const clap_plugin_tail_t *tail;
    uint32_t requests;
    bool callback_pending;
    bool active, processing;
    uint32_t max_frames;
    int channels;
    // port layout (fixed at activate)
    uint32_t n_in, n_out, main_in, main_out;
    clap_audio_buffer_t in_bufs[EC_MAX_PORTS], out_bufs[EC_MAX_PORTS];
    float **in_ptrs[EC_MAX_PORTS], **out_ptrs[EC_MAX_PORTS];
    // events for the current call
    clap_event_param_value_t *events;
    int n_events, cap_events;
    void **cookies;  // by parameter index; looked up by id
    uint32_t *cookie_ids;
    int n_cookies;
};

static void set_err(char *err, int errlen, const char *msg) {
    if (err && errlen > 0) snprintf(err, (size_t)errlen, "%s", msg);
}

// ---- host side ------------------------------------------------------------------------------------------------

static ec_inst *I(const clap_host_t *h) { return (ec_inst *)h->host_data; }
static void h_restart(const clap_host_t *h) { I(h)->requests |= 1u << 0; }
static void h_process(const clap_host_t *h) { I(h)->requests |= 1u << 1; }
static void h_callback(const clap_host_t *h) { I(h)->requests |= 1u << 2; I(h)->callback_pending = true; }
static void h_params_rescan(const clap_host_t *h, clap_param_rescan_flags f) { (void)f; I(h)->requests |= 1u << 4; }
static void h_params_clear(const clap_host_t *h, clap_id id, clap_param_clear_flags f) { (void)h; (void)id; (void)f; }
static void h_params_flush(const clap_host_t *h) { I(h)->requests |= 1u << 3; }
static void h_latency_changed(const clap_host_t *h) { I(h)->requests |= 1u << 5; }
static void h_tail_changed(const clap_host_t *h) { I(h)->requests |= 1u << 6; }
static bool h_ports_flag(const clap_host_t *h, uint32_t f) { (void)h; (void)f; return false; }
static void h_ports_rescan(const clap_host_t *h, uint32_t f) { (void)f; I(h)->requests |= 1u << 7; }
static void h_log(const clap_host_t *h, clap_log_severity s, const char *msg) {
    (void)h;
    fprintf(stderr, "clap log %d: %s\n", (int)s, msg ? msg : "");  // stderr: stdout carries the JSON result
}

static const clap_host_params_t HOST_PARAMS = {h_params_rescan, h_params_clear, h_params_flush};
static const clap_host_latency_t HOST_LATENCY = {h_latency_changed};
static const clap_host_tail_t HOST_TAIL = {h_tail_changed};
static const clap_host_audio_ports_t HOST_PORTS = {h_ports_flag, h_ports_rescan};
static const clap_host_log_t HOST_LOG = {h_log};

static const void *h_get_extension(const clap_host_t *h, const char *id) {
    (void)h;
    if (!strcmp(id, CLAP_EXT_PARAMS)) return &HOST_PARAMS;
    if (!strcmp(id, CLAP_EXT_LATENCY)) return &HOST_LATENCY;
    if (!strcmp(id, CLAP_EXT_TAIL)) return &HOST_TAIL;
    if (!strcmp(id, CLAP_EXT_AUDIO_PORTS)) return &HOST_PORTS;
    if (!strcmp(id, CLAP_EXT_LOG)) return &HOST_LOG;
    return NULL;  // no thread-check, no state, no gui, no note ports
}

// ---- event lists ------------------------------------------------------------------------------------------------

static uint32_t ev_size(const clap_input_events_t *l) { return (uint32_t)((ec_inst *)l->ctx)->n_events; }
static const clap_event_header_t *ev_get(const clap_input_events_t *l, uint32_t i) {
    ec_inst *x = (ec_inst *)l->ctx;
    return i < (uint32_t)x->n_events ? &x->events[i].header : NULL;
}
static bool ev_push(const clap_output_events_t *l, const clap_event_header_t *e) { (void)l; (void)e; return true; }

static void load_events(ec_inst *x, const ec_event *ev, int n) {
    if (n > x->cap_events) {
        x->events = realloc(x->events, sizeof(*x->events) * (size_t)n);
        x->cap_events = n;
    }
    x->n_events = n;
    for (int i = 0; i < n; i++) {
        void *cookie = NULL;
        for (int k = 0; k < x->n_cookies; k++)
            if (x->cookie_ids[k] == ev[i].param_id) { cookie = x->cookies[k]; break; }
        x->events[i] = (clap_event_param_value_t){
            .header = {.size = sizeof(clap_event_param_value_t), .time = ev[i].time, .space_id = CLAP_CORE_EVENT_SPACE_ID,
                       .type = CLAP_EVENT_PARAM_VALUE, .flags = 0},
            .param_id = ev[i].param_id, .cookie = cookie, .note_id = -1, .port_index = -1, .channel = -1, .key = -1,
            .value = ev[i].value};
    }
}

// ---- library ----------------------------------------------------------------------------------------------------

ec_lib *ec_open(const char *executable, const char *bundle, char *err, int errlen) {
    void *h = dlopen(executable, RTLD_NOW | RTLD_LOCAL);
    if (!h) { set_err(err, errlen, dlerror()); return NULL; }
    const clap_plugin_entry_t *entry = dlsym(h, "clap_entry");
    if (!entry) { set_err(err, errlen, "no clap_entry symbol"); return NULL; }
    if (!clap_version_is_compatible(entry->clap_version)) { set_err(err, errlen, "incompatible CLAP version"); return NULL; }
    if (!entry->init(bundle)) { set_err(err, errlen, "clap_entry.init returned false"); return NULL; }
    const clap_plugin_factory_t *f = entry->get_factory(CLAP_PLUGIN_FACTORY_ID);
    if (!f) { set_err(err, errlen, "no clap.plugin-factory"); return NULL; }
    ec_lib *lib = calloc(1, sizeof(*lib));
    lib->handle = h;
    lib->entry = entry;
    lib->factory = f;
    return lib;  // never deinit/dlclose: the process exits after one plugin, and some plugins crash on unload
}

int ec_plugin_count(ec_lib *lib) { return (int)lib->factory->get_plugin_count(lib->factory); }

const char *ec_plugin_desc(ec_lib *lib, int i, int field) {
    const clap_plugin_descriptor_t *d = lib->factory->get_plugin_descriptor(lib->factory, (uint32_t)i);
    if (!d) return NULL;
    switch (field) {
        case 0: return d->id;
        case 1: return d->name;
        case 2: return d->vendor;
        case 3: return d->version;
        default: return NULL;
    }
}

const char *ec_clap_version(ec_lib *lib, char *buf, int buflen) {
    clap_version_t v = lib->entry->clap_version;
    snprintf(buf, (size_t)buflen, "%u.%u.%u", v.major, v.minor, v.revision);
    return buf;
}

// ---- instance ---------------------------------------------------------------------------------------------------

ec_inst *ec_create(ec_lib *lib, const char *plugin_id, char *err, int errlen) {
    ec_inst *x = calloc(1, sizeof(*x));
    x->host = (clap_host_t){.clap_version = CLAP_VERSION_INIT, .host_data = x, .name = "earshot-render",
                            .vendor = "earshot", .url = "", .version = "0.4.0", .get_extension = h_get_extension,
                            .request_restart = h_restart, .request_process = h_process, .request_callback = h_callback};
    x->plugin = lib->factory->create_plugin(lib->factory, &x->host, plugin_id);
    if (!x->plugin) { set_err(err, errlen, "create_plugin returned NULL"); free(x); return NULL; }
    if (!x->plugin->init(x->plugin)) {
        set_err(err, errlen, "plugin init returned false");
        x->plugin->destroy(x->plugin);
        free(x);
        return NULL;
    }
    x->params = x->plugin->get_extension(x->plugin, CLAP_EXT_PARAMS);
    x->ports = x->plugin->get_extension(x->plugin, CLAP_EXT_AUDIO_PORTS);
    x->latency = x->plugin->get_extension(x->plugin, CLAP_EXT_LATENCY);
    x->tail = x->plugin->get_extension(x->plugin, CLAP_EXT_TAIL);
    if (x->params) {
        int n = (int)x->params->count(x->plugin);
        x->cookies = calloc((size_t)n + 1, sizeof(void *));
        x->cookie_ids = calloc((size_t)n + 1, sizeof(uint32_t));
        for (int i = 0; i < n; i++) {
            clap_param_info_t pi;
            if (x->params->get_info(x->plugin, (uint32_t)i, &pi)) {
                x->cookie_ids[x->n_cookies] = pi.id;
                x->cookies[x->n_cookies++] = pi.cookie;
            }
        }
    }
    return x;
}

static void free_ports(ec_inst *x) {
    for (uint32_t p = 0; p < x->n_in; p++) {
        if (x->in_ptrs[p])  // every input buffer is ours (the main one holds a copy of the caller's input)
            for (uint32_t c = 0; c < x->in_bufs[p].channel_count; c++) free(x->in_ptrs[p][c]);
        free(x->in_ptrs[p]);
        x->in_ptrs[p] = NULL;
    }
    for (uint32_t p = 0; p < x->n_out; p++) {
        if (p != x->main_out && x->out_ptrs[p])
            for (uint32_t c = 0; c < x->out_bufs[p].channel_count; c++) free(x->out_ptrs[p][c]);
        free(x->out_ptrs[p]);
        x->out_ptrs[p] = NULL;
    }
    x->n_in = x->n_out = 0;
}

void ec_destroy(ec_inst *x) {
    if (!x) return;
    if (x->processing) x->plugin->stop_processing(x->plugin);
    if (x->active) x->plugin->deactivate(x->plugin);
    x->plugin->destroy(x->plugin);
    free_ports(x);
    free(x->events);
    free(x->cookies);
    free(x->cookie_ids);
    free(x);
}

static bool port_info(ec_inst *x, uint32_t i, bool in, clap_audio_port_info_t *pi) {
    memset(pi, 0, sizeof(*pi));
    return x->ports->get(x->plugin, i, in, pi);
}

int ec_main_channels(ec_inst *x, bool is_input) {
    if (!x->ports) return -1;
    uint32_t n = x->ports->count(x->plugin, is_input);
    for (uint32_t i = 0; i < n; i++) {
        clap_audio_port_info_t pi;
        if (port_info(x, i, is_input, &pi) && (pi.flags & CLAP_AUDIO_PORT_IS_MAIN)) return (int)pi.channel_count;
    }
    return -2;
}

int ec_param_count(ec_inst *x) { return x->params ? (int)x->params->count(x->plugin) : 0; }

bool ec_param_info(ec_inst *x, int index, uint32_t *id, char *name, int namelen, char *module, int modlen,
                   double *min, double *max, double *def, uint32_t *flags) {
    clap_param_info_t pi;
    memset(&pi, 0, sizeof(pi));
    if (!x->params || !x->params->get_info(x->plugin, (uint32_t)index, &pi)) return false;
    *id = pi.id;
    snprintf(name, (size_t)namelen, "%s", pi.name);
    snprintf(module, (size_t)modlen, "%s", pi.module);
    *min = pi.min_value;
    *max = pi.max_value;
    *def = pi.default_value;
    *flags = pi.flags;
    return true;
}

bool ec_param_value(ec_inst *x, uint32_t id, double *value) {
    return x->params && x->params->get_value(x->plugin, id, value);
}

bool ec_flush(ec_inst *x, const ec_event *ev, int n) {
    if (!x->params || !x->params->flush) return false;
    load_events(x, ev, n);
    clap_input_events_t in = {.ctx = x, .size = ev_size, .get = ev_get};
    clap_output_events_t out = {.ctx = x, .try_push = ev_push};
    x->params->flush(x->plugin, &in, &out);
    x->n_events = 0;
    return true;
}

bool ec_activate(ec_inst *x, double rate, uint32_t max_frames, int channels, char *err, int errlen) {
    char msg[256];
    if (!x->ports) { set_err(err, errlen, "plugin has no clap.audio-ports extension"); return false; }
    x->n_in = x->ports->count(x->plugin, true);
    x->n_out = x->ports->count(x->plugin, false);
    if (x->n_in > EC_MAX_PORTS || x->n_out > EC_MAX_PORTS || x->n_out == 0) {
        snprintf(msg, sizeof msg, "unsupported port count: %u in, %u out", x->n_in, x->n_out);
        set_err(err, errlen, msg);
        x->n_in = x->n_out = 0;
        return false;
    }
    x->main_in = x->main_out = UINT32_MAX;
    for (int dir = 0; dir < 2; dir++) {
        bool in = dir == 0;
        uint32_t n = in ? x->n_in : x->n_out;
        for (uint32_t i = 0; i < n; i++) {
            clap_audio_port_info_t pi;
            if (!port_info(x, i, in, &pi)) {
                set_err(err, errlen, "audio-ports get failed");
                return false;
            }
            clap_audio_buffer_t *b = in ? &x->in_bufs[i] : &x->out_bufs[i];
            float ***pp = in ? &x->in_ptrs[i] : &x->out_ptrs[i];
            *b = (clap_audio_buffer_t){.channel_count = pi.channel_count};
            *pp = calloc(pi.channel_count + 1, sizeof(float *));
            bool is_main = (pi.flags & CLAP_AUDIO_PORT_IS_MAIN) && (in ? x->main_in : x->main_out) == UINT32_MAX;
            if (is_main) {
                if ((int)pi.channel_count != channels) {
                    snprintf(msg, sizeof msg, "main %s port has %u channels, %d requested", in ? "input" : "output",
                             pi.channel_count, channels);
                    set_err(err, errlen, msg);
                    return false;  // ports freed by ec_destroy
                }
                if (in) x->main_in = i; else x->main_out = i;
            }
            // non-main ports (sidechain, aux) get silence / scratch; the main input gets a copy of the caller's input
            if (!is_main || in)
                for (uint32_t c = 0; c < pi.channel_count; c++) (*pp)[c] = calloc(max_frames, sizeof(float));
            b->data32 = *pp;
        }
    }
    if (x->main_out == UINT32_MAX) { set_err(err, errlen, "no main output port"); return false; }
    x->max_frames = max_frames;
    x->channels = channels;
    if (!x->plugin->activate(x->plugin, rate, 1, max_frames)) {
        snprintf(msg, sizeof msg, "activate(%.0f Hz, 1..%u frames) refused", rate, max_frames);
        set_err(err, errlen, msg);
        return false;
    }
    x->active = true;
    return true;
}

void ec_reset(ec_inst *x) { x->plugin->reset(x->plugin); }

int32_t ec_process(ec_inst *x, float **in, float **out, uint32_t n, int64_t steady_time, const ec_event *ev, int nev) {
    if (!x->processing) {
        if (!x->plugin->start_processing(x->plugin)) return CLAP_PROCESS_ERROR;
        x->processing = true;
    }
    if (x->main_in != UINT32_MAX)
        for (int c = 0; c < x->channels; c++) memcpy(x->in_ptrs[x->main_in][c], in[c], n * sizeof(float));
    for (int c = 0; c < x->channels; c++) x->out_ptrs[x->main_out][c] = out[c];
    for (uint32_t p = 0; p < x->n_in; p++) x->in_bufs[p].constant_mask = 0;
    for (uint32_t p = 0; p < x->n_out; p++) x->out_bufs[p].constant_mask = 0;
    load_events(x, ev, nev);
    clap_input_events_t ie = {.ctx = x, .size = ev_size, .get = ev_get};
    clap_output_events_t oe = {.ctx = x, .try_push = ev_push};
    clap_process_t pr = {.steady_time = steady_time, .frames_count = n, .transport = NULL,
                         .audio_inputs = x->in_bufs, .audio_outputs = x->out_bufs,
                         .audio_inputs_count = x->n_in, .audio_outputs_count = x->n_out,
                         .in_events = &ie, .out_events = &oe};
    int32_t st = x->plugin->process(x->plugin, &pr);
    x->n_events = 0;
    if (x->callback_pending) {  // request_callback: on_main_thread between blocks (we are the main thread)
        x->callback_pending = false;
        x->plugin->on_main_thread(x->plugin);
    }
    return st;
}

int64_t ec_latency(ec_inst *x) { return x->latency ? (int64_t)x->latency->get(x->plugin) : -1; }
int64_t ec_tail(ec_inst *x) { return x->tail ? (int64_t)x->tail->get(x->plugin) : -1; }
uint32_t ec_requests(ec_inst *x) { return x->requests; }
