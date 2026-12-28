// earshot CLAP canaries (spec v0.4 section 8, phase 6): the six AU canaries of
// Sources/earshot-render/Canaries.swift rebuilt as one CLAP bundle, plus one clean plugin. Built by build.sh into
// capture/.build/clap-canaries/earshot-canaries.clap and loaded BY PATH: never installed in any plug-in folder.
// Plugin ids "earshot.canary.<kind>". Each defect the harness must catch:
//   cbsz  block-size-dependent: delays by the first process call's frame count (latency varies with block size)
//   clik  click-injecting: adds +0.01 to the first sample of every process call
//   ltcy  latency-misreporting: delays 64 samples, reports latency 0 (EARSHOT_LTCY_REPORT overrides, for the mutation)
//   hang  never returns from process
//   crsh  aborts in process
//   nans  emits NaN every 4800 samples
// Clean helper: gain (param id 0 "gain", 0..2, default 1; sample-accurate param events; reports latency 0, tail 0).
#include <clap/clap.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define RING (1 << 17)

static const char *KINDS[] = {"cbsz", "clik", "ltcy", "hang", "crsh", "nans", "gain"};
#define NKINDS 7
static const char *IDS[NKINDS] = {"earshot.canary.cbsz", "earshot.canary.clik", "earshot.canary.ltcy",
                                  "earshot.canary.hang", "earshot.canary.crsh", "earshot.canary.nans",
                                  "earshot.canary.gain"};
static const char *FEATURES[] = {CLAP_PLUGIN_FEATURE_AUDIO_EFFECT, NULL};
static clap_plugin_descriptor_t DESC[NKINDS];

typedef struct {
    clap_plugin_t plugin;
    const clap_host_t *host;
    int kind;  // index into KINDS
    double rate;
    float *ring[2];
    int w, delay;
    long count;
    double gain;
} canary;

static canary *C(const clap_plugin_t *p) { return (canary *)p->plugin_data; }

static bool c_init(const clap_plugin_t *p) { (void)p; return true; }
static void c_destroy(const clap_plugin_t *p) {
    canary *c = C(p);
    free(c->ring[0]);
    free(c->ring[1]);
    free(c);
}
static void c_reset(const clap_plugin_t *p) {
    canary *c = C(p);
    for (int ch = 0; ch < 2; ch++)
        if (c->ring[ch]) memset(c->ring[ch], 0, RING * sizeof(float));
    c->w = 0;
    c->count = 0;
    c->delay = !strcmp(KINDS[c->kind], "ltcy") ? 64 : 0;
}
static bool c_activate(const clap_plugin_t *p, double rate, uint32_t mn, uint32_t mx) {
    (void)mn; (void)mx;
    canary *c = C(p);
    c->rate = rate;
    for (int ch = 0; ch < 2; ch++) c->ring[ch] = calloc(RING, sizeof(float));
    c_reset(p);
    return true;
}
static void c_deactivate(const clap_plugin_t *p) {
    canary *c = C(p);
    for (int ch = 0; ch < 2; ch++) { free(c->ring[ch]); c->ring[ch] = NULL; }
}
static bool c_start(const clap_plugin_t *p) { (void)p; return true; }
static void c_stop(const clap_plugin_t *p) { (void)p; }

static void apply_event(canary *c, const clap_event_header_t *h) {
    if (h->space_id == CLAP_CORE_EVENT_SPACE_ID && h->type == CLAP_EVENT_PARAM_VALUE) {
        const clap_event_param_value_t *e = (const clap_event_param_value_t *)h;
        if (e->param_id == 0) c->gain = e->value;
    }
}

static clap_process_status c_process(const clap_plugin_t *p, const clap_process_t *pr) {
    canary *c = C(p);
    const char *k = KINDS[c->kind];
    uint32_t n = pr->frames_count;
    float **in = pr->audio_inputs[0].data32, **out = pr->audio_outputs[0].data32;
    uint32_t nch = pr->audio_outputs[0].channel_count;
    uint32_t nev = pr->in_events->size(pr->in_events), ei = 0;
    for (uint32_t i = 0; i < n; i++) {  // sample-accurate: apply every event due at or before sample i
        while (ei < nev) {
            const clap_event_header_t *h = pr->in_events->get(pr->in_events, ei);
            if (h->time > i) break;
            apply_event(c, h);
            ei++;
        }
        for (uint32_t ch = 0; ch < nch; ch++) out[ch][i] = in[ch][i] * (float)c->gain;
    }
    if (!strcmp(k, "hang")) {
        for (;;) usleep(100000);
    } else if (!strcmp(k, "crsh")) {
        abort();
    } else if (!strcmp(k, "cbsz") || !strcmp(k, "ltcy")) {
        if (c->delay == 0) c->delay = (int)n;  // the bug: one buffer of latency, sized by the first call
        for (uint32_t ch = 0; ch < nch; ch++)
            for (uint32_t i = 0; i < n; i++) {
                c->ring[ch][(c->w + i) & (RING - 1)] = out[ch][i];
                out[ch][i] = c->ring[ch][(c->w + i - c->delay) & (RING - 1)];
            }
        c->w = (c->w + (int)n) & (RING - 1);
    } else if (!strcmp(k, "clik")) {
        for (uint32_t ch = 0; ch < nch; ch++) out[ch][0] += 0.01f;
    } else if (!strcmp(k, "nans")) {
        for (uint32_t ch = 0; ch < nch; ch++)
            for (uint32_t i = 0; i < n; i++)
                if ((c->count + i) % 4800 == 100) out[ch][i] = NAN;
    }
    c->count += n;
    return CLAP_PROCESS_CONTINUE;
}

// ---- extensions -------------------------------------------------------------------------------------------------

static uint32_t ports_count(const clap_plugin_t *p, bool in) { (void)p; (void)in; return 1; }
static bool ports_get(const clap_plugin_t *p, uint32_t i, bool in, clap_audio_port_info_t *info) {
    (void)p;
    if (i != 0) return false;
    info->id = in ? 0 : 1;
    strcpy(info->name, in ? "in" : "out");
    info->flags = CLAP_AUDIO_PORT_IS_MAIN;
    info->channel_count = 2;
    info->port_type = CLAP_PORT_STEREO;
    info->in_place_pair = CLAP_INVALID_ID;
    return true;
}
static const clap_plugin_audio_ports_t PORTS = {ports_count, ports_get};

static uint32_t lat_get(const clap_plugin_t *p) {
    canary *c = C(p);
    if (!strcmp(KINDS[c->kind], "ltcy")) {  // the lie: reports 0 while delaying 64
        const char *o = getenv("EARSHOT_LTCY_REPORT");
        return o ? (uint32_t)atoi(o) : 0;
    }
    return !strcmp(KINDS[c->kind], "cbsz") ? (uint32_t)c->delay : 0;
}
static const clap_plugin_latency_t LATENCY = {lat_get};
static uint32_t tail_get(const clap_plugin_t *p) { (void)p; return 0; }
static const clap_plugin_tail_t TAIL = {tail_get};

static uint32_t par_count(const clap_plugin_t *p) { (void)p; return 1; }
static bool par_info(const clap_plugin_t *p, uint32_t i, clap_param_info_t *info) {
    (void)p;
    if (i != 0) return false;
    memset(info, 0, sizeof(*info));
    info->id = 0;
    info->flags = CLAP_PARAM_IS_AUTOMATABLE;
    strcpy(info->name, "gain");
    info->min_value = 0;
    info->max_value = 2;
    info->default_value = 1;
    return true;
}
static bool par_value(const clap_plugin_t *p, clap_id id, double *v) {
    if (id != 0) return false;
    *v = C(p)->gain;
    return true;
}
static bool par_to_text(const clap_plugin_t *p, clap_id id, double v, char *b, uint32_t cap) {
    (void)p; (void)id; (void)v; (void)b; (void)cap;
    return false;
}
static bool par_from_text(const clap_plugin_t *p, clap_id id, const char *t, double *v) {
    (void)p; (void)id; (void)t; (void)v;
    return false;
}
static void par_flush(const clap_plugin_t *p, const clap_input_events_t *in, const clap_output_events_t *out) {
    (void)out;
    for (uint32_t i = 0; i < in->size(in); i++) apply_event(C(p), in->get(in, i));
}
static const clap_plugin_params_t PARAMS = {par_count, par_info, par_value, par_to_text, par_from_text, par_flush};

static const void *c_ext(const clap_plugin_t *p, const char *id) {
    (void)p;
    if (!strcmp(id, CLAP_EXT_AUDIO_PORTS)) return &PORTS;
    if (!strcmp(id, CLAP_EXT_LATENCY)) return &LATENCY;
    if (!strcmp(id, CLAP_EXT_TAIL)) return &TAIL;
    if (!strcmp(id, CLAP_EXT_PARAMS)) return &PARAMS;
    return NULL;
}
static void c_main(const clap_plugin_t *p) { (void)p; }

// ---- factory and entry ------------------------------------------------------------------------------------------

static uint32_t f_count(const clap_plugin_factory_t *f) { (void)f; return NKINDS; }
static const clap_plugin_descriptor_t *f_desc(const clap_plugin_factory_t *f, uint32_t i) {
    (void)f;
    return i < NKINDS ? &DESC[i] : NULL;
}
static const clap_plugin_t *f_create(const clap_plugin_factory_t *f, const clap_host_t *host, const char *id) {
    (void)f;
    for (int i = 0; i < NKINDS; i++) {
        if (strcmp(id, IDS[i])) continue;
        canary *c = calloc(1, sizeof(*c));
        c->host = host;
        c->kind = i;
        c->gain = 1;
        c->plugin = (clap_plugin_t){&DESC[i], c, c_init, c_destroy, c_activate, c_deactivate, c_start, c_stop,
                                    c_reset, c_process, c_ext, c_main};
        return &c->plugin;
    }
    return NULL;
}
static const clap_plugin_factory_t FACTORY = {f_count, f_desc, f_create};

static bool e_init(const char *path) {
    (void)path;
    for (int i = 0; i < NKINDS; i++)
        DESC[i] = (clap_plugin_descriptor_t){.clap_version = CLAP_VERSION_INIT, .id = IDS[i], .name = KINDS[i],
                                             .vendor = "earshot", .url = "", .manual_url = "", .support_url = "",
                                             .version = "0.4.0", .description = "earshot render-harness canary",
                                             .features = FEATURES};
    return true;
}
static void e_deinit(void) {}
static const void *e_factory(const char *id) { return !strcmp(id, CLAP_PLUGIN_FACTORY_ID) ? &FACTORY : NULL; }

CLAP_EXPORT const clap_plugin_entry_t clap_entry = {CLAP_VERSION_INIT, e_init, e_deinit, e_factory};
