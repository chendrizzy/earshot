// earshot VST3 canaries (spec v0.4 section 8, phase 6b): the six AU/CLAP canaries rebuilt as one VST3 bundle, plus
// one clean plugin. Written directly against the official Steinberg pluginterfaces (no SDK library). Built by build.sh
// into capture/.build/vst3-canaries/earshot-canaries.vst3 and loaded BY PATH: never installed in any plug-in folder.
// Class names "earshot.canary.<kind>". Each defect the harness must catch:
//   cbsz  block-size-dependent: delays by the first audio process call's frame count (latency varies with block size)
//   clik  click-injecting: adds +0.01 to the first sample of every audio process call
//   ltcy  latency-misreporting: delays 64 samples, reports latency 0 (EARSHOT_LTCY_REPORT overrides, for the mutation)
//   hang  never returns from process
//   crsh  aborts in process
//   nans  emits NaN every 4800 samples
// Clean helper: gain (param id 0 "gain", normalized 0..1 -> gain 0..2, default 0.5 = unity; sample-accurate parameter
// points; reports latency 0, tail 0). One object is component, processor and edit controller. Stereo only.
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <vector>

#include "pluginterfaces/base/coreiids.cpp"
#include "pluginterfaces/base/funknown.cpp"
#include "pluginterfaces/vst/ivstaudioprocessor.h"
#include "pluginterfaces/vst/ivstcomponent.h"
#include "pluginterfaces/vst/ivsteditcontroller.h"
#include "pluginterfaces/vst/ivstparameterchanges.h"
#include "pluginterfaces/vst/vstspeaker.h"

using namespace Steinberg;
using namespace Steinberg::Vst;

namespace Steinberg {
namespace Vst {
DEF_CLASS_IID(IComponent)
DEF_CLASS_IID(IAudioProcessor)
DEF_CLASS_IID(IEditController)
}  // namespace Vst
}  // namespace Steinberg

#define RING (1 << 17)
static const char *KINDS[] = {"cbsz", "clik", "ltcy", "hang", "crsh", "nans", "gain"};
#define NKINDS 7

static void cid_of(int kind, TUID cid) {  // "earshotVST3c" + kind index: stable, unique per class
    memcpy(cid, "earshotVST3c", 12);
    cid[12] = cid[13] = cid[14] = 0;
    cid[15] = (char)kind;
}

static void str16(String128 dst, const char *s) {
    int i = 0;
    for (; s[i] && i < 127; i++) dst[i] = (TChar)s[i];
    dst[i] = 0;
}

class Canary : public IComponent, public IAudioProcessor, public IEditController {
public:
    explicit Canary(int k) : kind(k) {}
    // FUnknown
    tresult PLUGIN_API queryInterface(const TUID iid, void **obj) override {
        QUERY_INTERFACE(iid, obj, FUnknown::iid, IComponent)
        QUERY_INTERFACE(iid, obj, IPluginBase::iid, IComponent)
        QUERY_INTERFACE(iid, obj, IComponent::iid, IComponent)
        QUERY_INTERFACE(iid, obj, IAudioProcessor::iid, IAudioProcessor)
        QUERY_INTERFACE(iid, obj, IEditController::iid, IEditController)
        *obj = nullptr;
        return kNoInterface;
    }
    uint32 PLUGIN_API addRef() override { return ++refs; }
    uint32 PLUGIN_API release() override {
        uint32 r = --refs;
        if (r == 0) delete this;
        return r;
    }
    // IPluginBase (shared by IComponent and IEditController)
    tresult PLUGIN_API initialize(FUnknown *) override { return kResultOk; }
    tresult PLUGIN_API terminate() override { return kResultOk; }
    // IComponent
    tresult PLUGIN_API getControllerClassId(TUID) override { return kResultFalse; }  // same object
    tresult PLUGIN_API setIoMode(IoMode) override { return kResultOk; }
    int32 PLUGIN_API getBusCount(MediaType t, BusDirection) override { return t == kAudio ? 1 : 0; }
    tresult PLUGIN_API getBusInfo(MediaType t, BusDirection d, int32 i, BusInfo &b) override {
        if (t != kAudio || i != 0) return kInvalidArgument;
        b.mediaType = kAudio;
        b.direction = d;
        b.channelCount = 2;
        str16(b.name, d == kInput ? "in" : "out");
        b.busType = kMain;
        b.flags = BusInfo::kDefaultActive;
        return kResultOk;
    }
    tresult PLUGIN_API getRoutingInfo(RoutingInfo &, RoutingInfo &) override { return kNotImplemented; }
    tresult PLUGIN_API activateBus(MediaType, BusDirection, int32, TBool) override { return kResultOk; }
    tresult PLUGIN_API setActive(TBool state) override {
        for (int ch = 0; ch < 2; ch++) {
            free(ring[ch]);
            ring[ch] = state ? (float *)calloc(RING, sizeof(float)) : nullptr;
        }
        w = 0;
        count = 0;
        delay = !strcmp(KINDS[kind], "ltcy") ? 64 : 0;
        return kResultOk;
    }
    tresult PLUGIN_API setState(IBStream *) override { return kResultOk; }
    tresult PLUGIN_API getState(IBStream *) override { return kResultOk; }
    // IAudioProcessor
    tresult PLUGIN_API setBusArrangements(SpeakerArrangement *in, int32 nin, SpeakerArrangement *out,
                                          int32 nout) override {  // stereo only: anything else is refused
        return nin == 1 && nout == 1 && in[0] == SpeakerArr::kStereo && out[0] == SpeakerArr::kStereo ? kResultOk
                                                                                                    : kResultFalse;
    }
    tresult PLUGIN_API getBusArrangement(BusDirection, int32 i, SpeakerArrangement &a) override {
        if (i != 0) return kInvalidArgument;
        a = SpeakerArr::kStereo;
        return kResultOk;
    }
    tresult PLUGIN_API canProcessSampleSize(int32 s) override { return s == kSample32 ? kResultOk : kResultFalse; }
    uint32 PLUGIN_API getLatencySamples() override {
        if (!strcmp(KINDS[kind], "ltcy")) {  // the lie: reports 0 while delaying 64
            const char *o = getenv("EARSHOT_LTCY_REPORT");
            return o ? (uint32)atoi(o) : 0;
        }
        return !strcmp(KINDS[kind], "cbsz") ? (uint32)delay : 0;
    }
    tresult PLUGIN_API setupProcessing(ProcessSetup &) override { return kResultOk; }
    tresult PLUGIN_API setProcessing(TBool) override { return kResultOk; }
    uint32 PLUGIN_API getTailSamples() override { return 0; }
    tresult PLUGIN_API process(ProcessData &d) override {
        // gain points for param 0, in offset order (sample-accurate)
        std::vector<std::pair<int32, ParamValue>> pts;
        if (d.inputParameterChanges)
            for (int32 q = 0; q < d.inputParameterChanges->getParameterCount(); q++) {
                IParamValueQueue *vq = d.inputParameterChanges->getParameterData(q);
                if (!vq || vq->getParameterId() != 0) continue;
                for (int32 i = 0; i < vq->getPointCount(); i++) {
                    int32 off;
                    ParamValue v;
                    if (vq->getPoint(i, off, v) == kResultOk) pts.emplace_back(off, v);
                }
            }
        std::stable_sort(pts.begin(), pts.end(), [](auto &a, auto &b) { return a.first < b.first; });
        int32 n = d.numSamples;
        if (n == 0 || d.numOutputs < 1 || d.numInputs < 1) {  // parameter flush
            for (auto &p : pts) norm = p.second;
            return kResultOk;
        }
        float **in = d.inputs[0].channelBuffers32, **out = d.outputs[0].channelBuffers32;
        int32 nch = d.outputs[0].numChannels;
        size_t pi = 0;
        for (int32 i = 0; i < n; i++) {
            while (pi < pts.size() && pts[pi].first <= i) norm = pts[pi++].second;
            for (int32 ch = 0; ch < nch; ch++) out[ch][i] = in[ch][i] * (float)(2.0 * norm);
        }
        const char *k = KINDS[kind];
        if (!strcmp(k, "hang")) {
            for (;;) usleep(100000);
        } else if (!strcmp(k, "crsh")) {
            abort();
        } else if (!strcmp(k, "cbsz") || !strcmp(k, "ltcy")) {
            if (delay == 0) delay = n;  // the bug: one buffer of latency, sized by the first audio call
            for (int32 ch = 0; ch < nch; ch++)
                for (int32 i = 0; i < n; i++) {
                    ring[ch][(w + i) & (RING - 1)] = out[ch][i];
                    out[ch][i] = ring[ch][(w + i - delay) & (RING - 1)];
                }
            w = (w + n) & (RING - 1);
        } else if (!strcmp(k, "clik")) {
            for (int32 ch = 0; ch < nch; ch++) out[ch][0] += 0.01f;
        } else if (!strcmp(k, "nans")) {
            for (int32 ch = 0; ch < nch; ch++)
                for (int32 i = 0; i < n; i++)
                    if ((count + i) % 4800 == 100) out[ch][i] = NAN;
        }
        count += n;
        return kResultOk;
    }
    // IEditController
    tresult PLUGIN_API setComponentState(IBStream *) override { return kResultOk; }
    int32 PLUGIN_API getParameterCount() override { return 1; }
    tresult PLUGIN_API getParameterInfo(int32 i, ParameterInfo &p) override {
        if (i != 0) return kInvalidArgument;
        memset(&p, 0, sizeof p);
        p.id = 0;
        str16(p.title, "gain");
        str16(p.shortTitle, "gain");
        p.defaultNormalizedValue = 0.5;
        p.flags = ParameterInfo::kCanAutomate;
        return kResultOk;
    }
    tresult PLUGIN_API getParamStringByValue(ParamID, ParamValue, String128) override { return kNotImplemented; }
    tresult PLUGIN_API getParamValueByString(ParamID, TChar *, ParamValue &) override { return kNotImplemented; }
    ParamValue PLUGIN_API normalizedParamToPlain(ParamID, ParamValue v) override { return 2.0 * v; }
    ParamValue PLUGIN_API plainParamToNormalized(ParamID, ParamValue v) override { return v / 2.0; }
    ParamValue PLUGIN_API getParamNormalized(ParamID id) override { return id == 0 ? ctrlNorm : 0; }
    tresult PLUGIN_API setParamNormalized(ParamID id, ParamValue v) override {
        if (id != 0) return kInvalidArgument;
        ctrlNorm = v;
        return kResultOk;
    }
    tresult PLUGIN_API setComponentHandler(IComponentHandler *) override { return kResultOk; }
    IPlugView *PLUGIN_API createView(FIDString) override { return nullptr; }

private:
    virtual ~Canary() { setActive(false); }
    std::atomic<uint32> refs{1};
    int kind;
    double norm = 0.5, ctrlNorm = 0.5;  // processor value (from parameter changes) and controller value
    float *ring[2] = {nullptr, nullptr};
    int32 w = 0, delay = 0;
    long count = 0;
};

class Factory : public IPluginFactory2 {
public:
    tresult PLUGIN_API queryInterface(const TUID iid, void **obj) override {
        QUERY_INTERFACE(iid, obj, FUnknown::iid, IPluginFactory2)
        QUERY_INTERFACE(iid, obj, IPluginFactory::iid, IPluginFactory2)
        QUERY_INTERFACE(iid, obj, IPluginFactory2::iid, IPluginFactory2)
        *obj = nullptr;
        return kNoInterface;
    }
    uint32 PLUGIN_API addRef() override { return 1; }  // static object
    uint32 PLUGIN_API release() override { return 1; }
    tresult PLUGIN_API getFactoryInfo(PFactoryInfo *info) override {
        *info = PFactoryInfo("earshot", "", "", PFactoryInfo::kNoFlags);
        return kResultOk;
    }
    int32 PLUGIN_API countClasses() override { return NKINDS; }
    tresult PLUGIN_API getClassInfo(int32 i, PClassInfo *info) override {
        if (i < 0 || i >= NKINDS) return kInvalidArgument;
        TUID cid;
        cid_of(i, cid);
        char name[64];
        snprintf(name, sizeof name, "earshot.canary.%s", KINDS[i]);
        *info = PClassInfo(cid, PClassInfo::kManyInstances, kVstAudioEffectClass, name);
        return kResultOk;
    }
    tresult PLUGIN_API getClassInfo2(int32 i, PClassInfo2 *info) override {
        if (i < 0 || i >= NKINDS) return kInvalidArgument;
        TUID cid;
        cid_of(i, cid);
        char name[64];
        snprintf(name, sizeof name, "earshot.canary.%s", KINDS[i]);
        *info = PClassInfo2(cid, PClassInfo::kManyInstances, kVstAudioEffectClass, name, kDistributable, "Fx",
                            "earshot", "0.4.0", kVstVersionString);
        return kResultOk;
    }
    tresult PLUGIN_API createInstance(FIDString cid, FIDString iid, void **obj) override {
        *obj = nullptr;
        for (int i = 0; i < NKINDS; i++) {
            TUID c;
            cid_of(i, c);
            if (memcmp(c, cid, sizeof(TUID)) != 0) continue;
            auto *x = new Canary(i);
            tresult r = x->queryInterface(iid, obj);
            x->release();
            return r;
        }
        return kNoInterface;
    }
};
static Factory gFactory;

extern "C" {
SMTG_EXPORT_SYMBOL IPluginFactory *PLUGIN_API GetPluginFactory() { return &gFactory; }
SMTG_EXPORT_SYMBOL bool bundleEntry(void *) { return true; }
SMTG_EXPORT_SYMBOL bool bundleExit() { return true; }
}
