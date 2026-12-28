// Minimal offline VST3 host for earshot-render (spec v0.4 section 4, phase 6b; VST3 host support). Official Steinberg
// VST3 SDK interfaces (pluginterfaces, MIT since 3.8), kept OUT of the repo tree: capture/vst3/fetch-sdk.sh pins it.
// Built without the SDK, every call fails with an error that says so (the rest of earshot-render is unaffected).
// One thread does everything (it is the UI thread and the audio thread). Float32 (kSample32), offline process mode,
// main audio busses only (other busses get silence), parameter changes only (no note/MIDI events), no editor.
#pragma once
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ev3_lib ev3_lib;
typedef struct ev3_inst ev3_inst;

/// One parameter change. offset = sample offset inside the process call. value = NORMALIZED (0..1, VST3 native).
typedef struct ev3_event {
    int32_t offset;
    uint32_t param_id;
    double value;
} ev3_event;

/// true if this build has the SDK compiled in.
bool ev3_available(void);
/// SDK version string the host was compiled against ("" without the SDK).
const char *ev3_sdk_version(void);

/// Load the .vst3 bundle by path (CFBundle, bundleEntry, GetPluginFactory). NULL + err on failure.
ev3_lib *ev3_open(const char *bundle, char *err, int errlen);
/// Number of audio-effect classes ("Audio Module Class") in the factory.
int ev3_class_count(ev3_lib *lib);
/// Class i strings (field: 0 class id as 32 hex chars, 1 name, 2 vendor, 3 version, 4 sub-categories,
/// 5 SDK version the plugin was built with); "" if absent. Copied into buf.
const char *ev3_class_desc(ev3_lib *lib, int i, int field, char *buf, int buflen);

/// createInstance(IComponent) + initialize, the edit controller (same object or its own class, connected and given the
/// component state), the component handler. NULL + err on failure.
ev3_inst *ev3_create(ev3_lib *lib, int index, char *err, int errlen);
void ev3_destroy(ev3_inst *inst);

/// Main audio bus channel counts as reported by getBusInfo (-1: no audio bus in that direction).
int ev3_main_channels(ev3_inst *inst, bool is_input);

int ev3_param_count(ev3_inst *inst);
/// Parameter i: id, title, units, default (normalized), step count, flags. false if the plugin has no controller.
bool ev3_param_info(ev3_inst *inst, int index, uint32_t *id, char *title, int titlelen, char *units, int unitslen,
                    double *def, int32_t *steps, int32_t *flags);
/// Controller's current normalized value and its plain value (normalizedParamToPlain). false without a controller.
bool ev3_param_value(ev3_inst *inst, uint32_t id, double *normalized, double *plain);
/// Set the controller's view of a parameter (the processor receives it as a parameter change).
void ev3_param_set(ev3_inst *inst, uint32_t id, double normalized);

/// setBusArrangements (mono or stereo main busses, `channels`), setupProcessing(kOffline, kSample32, max_frames, rate),
/// setActive(true), setProcessing(true). false + err when the plugin refuses.
bool ev3_activate(ev3_inst *inst, double rate, int32_t max_frames, int channels, char *err, int errlen);
/// One process call: in/out are `channels` planar float buffers of n frames (n may be 0: a parameter flush).
/// Returns the tresult (0 = kResultOk). Events must be sorted by offset and inside [0, max(n, 1)).
int32_t ev3_process(ev3_inst *inst, float **in, float **out, int32_t n, int64_t project_time, const ev3_event *ev,
                    int nev);

/// getLatencySamples / getTailSamples (UINT32_MAX = kInfiniteTail).
uint32_t ev3_latency(ev3_inst *inst);
uint32_t ev3_tail(ev3_inst *inst);
/// restartComponent flags the plugin sent so far (VST3 RestartFlags, OR-ed: 8 = kLatencyChanged, ...).
int32_t ev3_restart_flags(ev3_inst *inst);

#ifdef __cplusplus
}
#endif
