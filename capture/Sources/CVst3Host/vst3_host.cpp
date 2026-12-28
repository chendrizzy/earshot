// Minimal offline VST3 host (see include/CVst3Host.h). Compiled against the official Steinberg pluginterfaces found
// on the header search path (Package.swift adds $EARSHOT_VST3_SDK or ~/.cache/earshot/vst3sdk); without them every
// entry point reports that the SDK is missing, so the capture daemon and the AU/CLAP paths still build.
#include "CVst3Host.h"

#include <cstdio>
#include <cstring>

#if __has_include("pluginterfaces/vst/ivstaudioprocessor.h")
#define EV3_HAVE_SDK 1
#else
#define EV3_HAVE_SDK 0
#endif

static void seterr(char *err, int errlen, const char *msg) {
    if (err && errlen > 0) snprintf(err, (size_t)errlen, "%s", msg);
}

#if !EV3_HAVE_SDK

static const char *kNoSdk = "earshot-render was built without the VST3 SDK: run capture/vst3/fetch-sdk.sh, then "
                            "swift build -c release --product earshot-render in capture/";
extern "C" {
bool ev3_available(void) { return false; }
const char *ev3_sdk_version(void) { return ""; }
ev3_lib *ev3_open(const char *, char *err, int errlen) { seterr(err, errlen, kNoSdk); return nullptr; }
int ev3_class_count(ev3_lib *) { return 0; }
const char *ev3_class_desc(ev3_lib *, int, int, char *buf, int buflen) { seterr(buf, buflen, ""); return buf; }
ev3_inst *ev3_create(ev3_lib *, int, char *err, int errlen) { seterr(err, errlen, kNoSdk); return nullptr; }
void ev3_destroy(ev3_inst *) {}
int ev3_main_channels(ev3_inst *, bool) { return -1; }
int ev3_param_count(ev3_inst *) { return 0; }
bool ev3_param_info(ev3_inst *, int, uint32_t *, char *, int, char *, int, double *, int32_t *, int32_t *) { return false; }
bool ev3_param_value(ev3_inst *, uint32_t, double *, double *) { return false; }
void ev3_param_set(ev3_inst *, uint32_t, double) {}
bool ev3_activate(ev3_inst *, double, int32_t, int, char *err, int errlen) { seterr(err, errlen, kNoSdk); return false; }
int32_t ev3_process(ev3_inst *, float **, float **, int32_t, int64_t, const ev3_event *, int) { return -1; }
uint32_t ev3_latency(ev3_inst *) { return 0; }
uint32_t ev3_tail(ev3_inst *) { return 0; }
int32_t ev3_restart_flags(ev3_inst *) { return 0; }
}

#else

#include <CoreFoundation/CoreFoundation.h>

#include <deque>
#include <string>
#include <vector>

// FUID / FUnknown support and the base interface ids, straight from the SDK (one translation unit)
#include "pluginterfaces/base/coreiids.cpp"
#include "pluginterfaces/base/funknown.cpp"
#include "pluginterfaces/vst/ivstaudioprocessor.h"
#include "pluginterfaces/vst/ivstcomponent.h"
#include "pluginterfaces/vst/ivsteditcontroller.h"
#include "pluginterfaces/vst/ivstevents.h"
#include "pluginterfaces/vst/ivsthostapplication.h"
#include "pluginterfaces/vst/ivstmessage.h"
#include "pluginterfaces/vst/ivstparameterchanges.h"
#include "pluginterfaces/vst/ivstprocesscontext.h"
#include "pluginterfaces/vst/vstspeaker.h"

using namespace Steinberg;
using namespace Steinberg::Vst;

namespace Steinberg {
namespace Vst {
DEF_CLASS_IID(IComponent)
DEF_CLASS_IID(IAudioProcessor)
DEF_CLASS_IID(IEditController)
DEF_CLASS_IID(IComponentHandler)
DEF_CLASS_IID(IHostApplication)
DEF_CLASS_IID(IConnectionPoint)
DEF_CLASS_IID(IParamValueQueue)
DEF_CLASS_IID(IParameterChanges)
DEF_CLASS_IID(IEventList)
}  // namespace Vst
}  // namespace Steinberg

// Host-side objects are owned by the host and outlive every plugin reference: reference counting is a no-op.
#define EV3_NO_REFCOUNT \
    uint32 PLUGIN_API addRef() override { return 1; } \
    uint32 PLUGIN_API release() override { return 1; }

static std::string utf8(const TChar *s) {
    int n = 0;
    while (s[n] && n < 128) n++;
    CFStringRef cf = CFStringCreateWithCharacters(nullptr, reinterpret_cast<const UniChar *>(s), n);
    char buf[512] = {0};
    if (cf) {
        CFStringGetCString(cf, buf, sizeof buf, kCFStringEncodingUTF8);
        CFRelease(cf);
    }
    return buf;
}

struct HostApp : IHostApplication {
    tresult PLUGIN_API queryInterface(const TUID iid, void **obj) override {
        QUERY_INTERFACE(iid, obj, FUnknown::iid, IHostApplication)
        QUERY_INTERFACE(iid, obj, IHostApplication::iid, IHostApplication)
        *obj = nullptr;
        return kNoInterface;
    }
    EV3_NO_REFCOUNT
    tresult PLUGIN_API getName(String128 name) override {
        const char *s = "earshot-render";
        int i = 0;
        for (; s[i] && i < 127; i++) name[i] = (TChar)s[i];
        name[i] = 0;
        return kResultOk;
    }
    // shortcut: no host-created IMessage/IAttributeList; a plugin that needs them for component-controller messaging
    // gets kNotImplemented (offline audio does not need them in the plugins tried); add them if one refuses to render
    tresult PLUGIN_API createInstance(TUID, TUID, void **obj) override {
        *obj = nullptr;
        return kNotImplemented;
    }
};
static HostApp gHost;

struct Handler : IComponentHandler {
    int32 restart = 0;
    tresult PLUGIN_API queryInterface(const TUID iid, void **obj) override {
        QUERY_INTERFACE(iid, obj, FUnknown::iid, IComponentHandler)
        QUERY_INTERFACE(iid, obj, IComponentHandler::iid, IComponentHandler)
        *obj = nullptr;
        return kNoInterface;
    }
    EV3_NO_REFCOUNT
    tresult PLUGIN_API beginEdit(ParamID) override { return kResultOk; }
    tresult PLUGIN_API performEdit(ParamID, ParamValue) override { return kResultOk; }
    tresult PLUGIN_API endEdit(ParamID) override { return kResultOk; }
    tresult PLUGIN_API restartComponent(int32 flags) override {
        restart |= flags;
        return kResultOk;
    }
};

struct MemStream : IBStream {
    std::vector<char> data;
    int64 pos = 0;
    tresult PLUGIN_API queryInterface(const TUID iid, void **obj) override {
        QUERY_INTERFACE(iid, obj, FUnknown::iid, IBStream)
        QUERY_INTERFACE(iid, obj, IBStream::iid, IBStream)
        *obj = nullptr;
        return kNoInterface;
    }
    EV3_NO_REFCOUNT
    tresult PLUGIN_API read(void *buf, int32 n, int32 *got) override {
        int32 k = (int32)std::max<int64>(0, std::min<int64>(n, (int64)data.size() - pos));
        if (k > 0) memcpy(buf, data.data() + pos, (size_t)k);
        pos += k;
        if (got) *got = k;
        return kResultOk;
    }
    tresult PLUGIN_API write(void *buf, int32 n, int32 *put) override {
        if (n < 0) return kInvalidArgument;
        if ((int64)data.size() < pos + n) data.resize((size_t)(pos + n));
        if (n > 0) memcpy(data.data() + pos, buf, (size_t)n);
        pos += n;
        if (put) *put = n;
        return kResultOk;
    }
    tresult PLUGIN_API seek(int64 p, int32 mode, int64 *res) override {
        int64 np = mode == kIBSeekSet ? p : mode == kIBSeekCur ? pos + p : (int64)data.size() + p;
        if (np < 0) return kResultFalse;
        pos = np;
        if (res) *res = pos;
        return kResultOk;
    }
    tresult PLUGIN_API tell(int64 *p) override {
        if (p) *p = pos;
        return kResultOk;
    }
};

struct Queue : IParamValueQueue {
    ParamID id = 0;
    std::vector<std::pair<int32, ParamValue>> pts;
    tresult PLUGIN_API queryInterface(const TUID iid, void **obj) override {
        QUERY_INTERFACE(iid, obj, FUnknown::iid, IParamValueQueue)
        QUERY_INTERFACE(iid, obj, IParamValueQueue::iid, IParamValueQueue)
        *obj = nullptr;
        return kNoInterface;
    }
    EV3_NO_REFCOUNT
    ParamID PLUGIN_API getParameterId() override { return id; }
    int32 PLUGIN_API getPointCount() override { return (int32)pts.size(); }
    tresult PLUGIN_API getPoint(int32 i, int32 &off, ParamValue &v) override {
        if (i < 0 || i >= (int32)pts.size()) return kResultFalse;
        off = pts[(size_t)i].first;
        v = pts[(size_t)i].second;
        return kResultOk;
    }
    tresult PLUGIN_API addPoint(int32 off, ParamValue v, int32 &index) override {
        pts.emplace_back(off, v);
        index = (int32)pts.size() - 1;
        return kResultOk;
    }
};

struct Changes : IParameterChanges {
    std::deque<Queue> qs;  // deque: queue addresses stay valid while the plugin adds more
    tresult PLUGIN_API queryInterface(const TUID iid, void **obj) override {
        QUERY_INTERFACE(iid, obj, FUnknown::iid, IParameterChanges)
        QUERY_INTERFACE(iid, obj, IParameterChanges::iid, IParameterChanges)
        *obj = nullptr;
        return kNoInterface;
    }
    EV3_NO_REFCOUNT
    int32 PLUGIN_API getParameterCount() override { return (int32)qs.size(); }
    IParamValueQueue *PLUGIN_API getParameterData(int32 i) override {
        return i >= 0 && i < (int32)qs.size() ? &qs[(size_t)i] : nullptr;
    }
    IParamValueQueue *PLUGIN_API addParameterData(const ParamID &id, int32 &index) override {
        for (size_t i = 0; i < qs.size(); i++)
            if (qs[i].id == id) { index = (int32)i; return &qs[i]; }
        qs.emplace_back();
        qs.back().id = id;
        index = (int32)qs.size() - 1;
        return &qs.back();
    }
};

struct Events : IEventList {  // no note/MIDI events are sent; events the plugin outputs are dropped
    tresult PLUGIN_API queryInterface(const TUID iid, void **obj) override {
        QUERY_INTERFACE(iid, obj, FUnknown::iid, IEventList)
        QUERY_INTERFACE(iid, obj, IEventList::iid, IEventList)
        *obj = nullptr;
        return kNoInterface;
    }
    EV3_NO_REFCOUNT
    int32 PLUGIN_API getEventCount() override { return 0; }
    tresult PLUGIN_API getEvent(int32, Event &) override { return kResultFalse; }
    tresult PLUGIN_API addEvent(Event &) override { return kResultOk; }
};

struct ClassRec {
    TUID cid;
    std::string name, vendor, version, subcats, sdk;
};

struct ev3_lib {
    CFBundleRef bundle = nullptr;
    IPluginFactory *factory = nullptr;
    std::vector<ClassRec> classes;
};

struct Bus {
    int32 channels = 0;
    std::vector<std::vector<float>> bufs;
    std::vector<float *> ptrs;
};

struct ev3_inst {
    ev3_lib *lib = nullptr;
    IComponent *comp = nullptr;
    IAudioProcessor *proc = nullptr;
    IEditController *ctrl = nullptr;
    bool separateCtrl = false;
    IConnectionPoint *cpComp = nullptr, *cpCtrl = nullptr;
    Handler handler;
    bool active = false, processing = false;
    double rate = 48000;
    int channels = 2;
    std::vector<Bus> ins, outs;  // every audio bus; the main bus (0) gets the caller's buffers
    Changes inChanges, outChanges;
    Events inEvents, outEvents;
};

extern "C" {

bool ev3_available(void) { return true; }
const char *ev3_sdk_version(void) { return kVstVersionString; }

ev3_lib *ev3_open(const char *path, char *err, int errlen) {
    CFURLRef url = CFURLCreateFromFileSystemRepresentation(nullptr, (const UInt8 *)path, (CFIndex)strlen(path), true);
    CFBundleRef b = url ? CFBundleCreate(nullptr, url) : nullptr;
    if (url) CFRelease(url);
    if (!b) { seterr(err, errlen, "not a bundle"); return nullptr; }
    CFErrorRef cfe = nullptr;
    if (!CFBundleLoadExecutableAndReturnError(b, &cfe)) {
        std::string msg = "bundle executable did not load";
        if (cfe) {
            CFStringRef d = CFErrorCopyDescription(cfe);
            char buf[400] = {0};
            if (d) { CFStringGetCString(d, buf, sizeof buf, kCFStringEncodingUTF8); CFRelease(d); }
            msg += std::string(": ") + buf;
            CFRelease(cfe);
        }
        seterr(err, errlen, msg.c_str());
        CFRelease(b);
        return nullptr;
    }
    typedef bool (*EntryFn)(CFBundleRef);
    typedef IPluginFactory *(*FactoryFn)();
    auto entry = (EntryFn)CFBundleGetFunctionPointerForName(b, CFSTR("bundleEntry"));
    if (!entry) entry = (EntryFn)CFBundleGetFunctionPointerForName(b, CFSTR("BundleEntry"));
    auto getFactory = (FactoryFn)CFBundleGetFunctionPointerForName(b, CFSTR("GetPluginFactory"));
    if (!getFactory) { seterr(err, errlen, "no GetPluginFactory export: not a VST3 module"); return nullptr; }
    if (entry && !entry(b)) { seterr(err, errlen, "bundleEntry returned false"); return nullptr; }
    IPluginFactory *f = getFactory();
    if (!f) { seterr(err, errlen, "GetPluginFactory returned null"); return nullptr; }
    auto *lib = new ev3_lib;
    lib->bundle = b;
    lib->factory = f;
    PFactoryInfo fi;
    std::string fvendor = f->getFactoryInfo(&fi) == kResultOk ? fi.vendor : "";
    IPluginFactory2 *f2 = nullptr;
    if (f->queryInterface(IPluginFactory2::iid, (void **)&f2) != kResultOk) f2 = nullptr;
    for (int32 i = 0; i < f->countClasses(); i++) {
        ClassRec r;
        PClassInfo2 c2;
        PClassInfo c;
        if (f2 && f2->getClassInfo2(i, &c2) == kResultOk) {
            if (strcmp(c2.category, kVstAudioEffectClass) != 0) continue;
            r ={{}, c2.name, c2.vendor[0] ? c2.vendor : fvendor, c2.version, c2.subCategories, c2.sdkVersion};
            memcpy(r.cid, c2.cid, sizeof(TUID));
        } else if (f->getClassInfo(i, &c) == kResultOk) {
            if (strcmp(c.category, kVstAudioEffectClass) != 0) continue;
            r = {{}, c.name, fvendor, "", "", ""};
            memcpy(r.cid, c.cid, sizeof(TUID));
        } else {
            continue;
        }
        lib->classes.push_back(r);
    }
    if (f2) f2->release();
    return lib;
}

int ev3_class_count(ev3_lib *lib) { return (int)lib->classes.size(); }

const char *ev3_class_desc(ev3_lib *lib, int i, int field, char *buf, int buflen) {
    seterr(buf, buflen, "");
    if (i < 0 || i >= (int)lib->classes.size()) return buf;
    const ClassRec &r = lib->classes[(size_t)i];
    if (field == 0) {
        std::string hex;
        char h[3];
        for (int k = 0; k < 16; k++) { snprintf(h, sizeof h, "%02X", (unsigned char)r.cid[k]); hex += h; }
        seterr(buf, buflen, hex.c_str());
    } else {
        const std::string *s[] = {nullptr, &r.name, &r.vendor, &r.version, &r.subcats, &r.sdk};
        if (field < 6) seterr(buf, buflen, s[field]->c_str());
    }
    return buf;
}

ev3_inst *ev3_create(ev3_lib *lib, int index, char *err, int errlen) {
    if (index < 0 || index >= (int)lib->classes.size()) { seterr(err, errlen, "class index out of range"); return nullptr; }
    auto *x = new ev3_inst;
    x->lib = lib;
    const ClassRec &r = lib->classes[(size_t)index];
    if (lib->factory->createInstance(r.cid, IComponent_iid, (void **)&x->comp) != kResultOk || !x->comp) {
        seterr(err, errlen, "createInstance(IComponent) failed");
        delete x;
        return nullptr;
    }
    if (x->comp->initialize(&gHost) != kResultOk) {
        seterr(err, errlen, "IComponent::initialize failed");
        x->comp->release();
        delete x;
        return nullptr;
    }
    if (x->comp->queryInterface(IAudioProcessor_iid, (void **)&x->proc) != kResultOk || !x->proc) {
        seterr(err, errlen, "component has no IAudioProcessor");
        ev3_destroy(x);
        return nullptr;
    }
    if (x->comp->queryInterface(IEditController_iid, (void **)&x->ctrl) != kResultOk) {
        x->ctrl = nullptr;
        TUID ccid;
        if (x->comp->getControllerClassId(ccid) == kResultOk &&
            lib->factory->createInstance(ccid, IEditController_iid, (void **)&x->ctrl) == kResultOk && x->ctrl) {
            x->separateCtrl = true;
            if (x->ctrl->initialize(&gHost) != kResultOk) {
                x->ctrl->release();
                x->ctrl = nullptr;
                x->separateCtrl = false;
            }
        } else {
            x->ctrl = nullptr;
        }
    }
    if (x->ctrl) {
        if (x->separateCtrl && x->comp->queryInterface(IConnectionPoint_iid, (void **)&x->cpComp) == kResultOk &&
            x->ctrl->queryInterface(IConnectionPoint_iid, (void **)&x->cpCtrl) == kResultOk) {
            x->cpComp->connect(x->cpCtrl);
            x->cpCtrl->connect(x->cpComp);
        }
        MemStream s;
        if (x->comp->getState(&s) == kResultOk) {
            s.seek(0, IBStream::kIBSeekSet, nullptr);
            x->ctrl->setComponentState(&s);
        }
        x->ctrl->setComponentHandler(&x->handler);
    }
    for (int dir = 0; dir < 2; dir++) {
        auto &v = dir == 0 ? x->ins : x->outs;
        int32 n = x->comp->getBusCount(kAudio, dir == 0 ? kInput : kOutput);
        for (int32 i = 0; i < n; i++) {
            BusInfo bi;
            Bus b;
            b.channels = x->comp->getBusInfo(kAudio, dir == 0 ? kInput : kOutput, i, bi) == kResultOk ? bi.channelCount : 0;
            v.push_back(b);
        }
    }
    return x;
}

void ev3_destroy(ev3_inst *x) {
    if (!x) return;
    if (x->processing) x->proc->setProcessing(false);
    if (x->active) x->comp->setActive(false);
    if (x->cpComp && x->cpCtrl) {
        x->cpComp->disconnect(x->cpCtrl);
        x->cpCtrl->disconnect(x->cpComp);
    }
    if (x->cpComp) x->cpComp->release();
    if (x->cpCtrl) x->cpCtrl->release();
    if (x->ctrl) {
        x->ctrl->setComponentHandler(nullptr);
        if (x->separateCtrl) x->ctrl->terminate();
        x->ctrl->release();
    }
    if (x->proc) x->proc->release();
    if (x->comp) {
        x->comp->terminate();
        x->comp->release();
    }
    delete x;
}

int ev3_main_channels(ev3_inst *x, bool in) {
    auto &v = in ? x->ins : x->outs;
    return v.empty() ? -1 : v[0].channels;
}

int ev3_param_count(ev3_inst *x) { return x->ctrl ? x->ctrl->getParameterCount() : 0; }

bool ev3_param_info(ev3_inst *x, int i, uint32_t *id, char *title, int titlelen, char *units, int unitslen,
                    double *def, int32_t *steps, int32_t *flags) {
    ParameterInfo pi;
    if (!x->ctrl || x->ctrl->getParameterInfo(i, pi) != kResultOk) return false;
    *id = pi.id;
    seterr(title, titlelen, utf8(pi.title).c_str());
    seterr(units, unitslen, utf8(pi.units).c_str());
    *def = pi.defaultNormalizedValue;
    *steps = pi.stepCount;
    *flags = pi.flags;
    return true;
}

bool ev3_param_value(ev3_inst *x, uint32_t id, double *norm, double *plain) {
    if (!x->ctrl) return false;
    *norm = x->ctrl->getParamNormalized(id);
    *plain = x->ctrl->normalizedParamToPlain(id, *norm);
    return true;
}

void ev3_param_set(ev3_inst *x, uint32_t id, double v) {
    if (x->ctrl) x->ctrl->setParamNormalized(id, v);
}

bool ev3_activate(ev3_inst *x, double rate, int32_t max_frames, int channels, char *err, int errlen) {
    char msg[256];
    if (x->outs.empty()) { seterr(err, errlen, "no audio output bus"); return false; }
    if (channels != 1 && channels != 2) { seterr(err, errlen, "only 1 or 2 channels are hosted"); return false; }
    if (x->proc->canProcessSampleSize(kSample32) != kResultOk) {
        seterr(err, errlen, "plugin refuses 32-bit float processing");
        return false;
    }
    SpeakerArrangement want = channels == 1 ? SpeakerArr::kMono : SpeakerArr::kStereo;
    std::vector<SpeakerArrangement> ia, oa;
    for (int dir = 0; dir < 2; dir++) {
        auto &v = dir == 0 ? x->ins : x->outs;
        auto &a = dir == 0 ? ia : oa;
        for (size_t i = 0; i < v.size(); i++) {
            SpeakerArrangement cur = 0;
            x->proc->getBusArrangement(dir == 0 ? kInput : kOutput, (int32)i, cur);
            a.push_back(i == 0 ? want : cur);
        }
    }
    x->proc->setBusArrangements(ia.data(), (int32)ia.size(), oa.data(), (int32)oa.size());
    // what the plugin actually took (setBusArrangements may refuse and keep its own)
    for (int dir = 0; dir < 2; dir++) {
        auto &v = dir == 0 ? x->ins : x->outs;
        for (size_t i = 0; i < v.size(); i++) {
            SpeakerArrangement got = 0;
            x->proc->getBusArrangement(dir == 0 ? kInput : kOutput, (int32)i, got);
            v[i].channels = SpeakerArr::getChannelCount(got);
            if (i == 0 && v[i].channels != channels) {
                snprintf(msg, sizeof msg, "main %s bus has %d channels, %d requested", dir == 0 ? "input" : "output",
                         v[i].channels, channels);
                seterr(err, errlen, msg);
                return false;
            }
            v[i].bufs.assign((size_t)v[i].channels, std::vector<float>((size_t)std::max(max_frames, 1), 0.f));
            v[i].ptrs.clear();
            for (auto &b : v[i].bufs) v[i].ptrs.push_back(b.data());
        }
        if (!v.empty()) x->comp->activateBus(kAudio, dir == 0 ? kInput : kOutput, 0, true);
    }
    ProcessSetup setup{kOffline, kSample32, max_frames, rate};
    if (x->proc->setupProcessing(setup) != kResultOk) {
        snprintf(msg, sizeof msg, "setupProcessing(%.0f Hz, max %d frames) refused", rate, max_frames);
        seterr(err, errlen, msg);
        return false;
    }
    if (x->comp->setActive(true) != kResultOk) { seterr(err, errlen, "setActive(true) refused"); return false; }
    x->active = true;
    x->proc->setProcessing(true);  // many plugins return kNotImplemented here; that is not a refusal
    x->processing = true;
    x->rate = rate;
    x->channels = channels;
    return true;
}

int32_t ev3_process(ev3_inst *x, float **in, float **out, int32_t n, int64_t t, const ev3_event *ev, int nev) {
    x->inChanges.qs.clear();
    x->outChanges.qs.clear();
    for (int i = 0; i < nev; i++) {
        int32 idx;
        x->inChanges.addParameterData(ev[i].param_id, idx)->addPoint(ev[i].offset, ev[i].value, idx);
    }
    std::vector<AudioBusBuffers> ib(x->ins.size()), ob(x->outs.size());
    for (int dir = 0; dir < 2; dir++) {
        auto &v = dir == 0 ? x->ins : x->outs;
        auto &bb = dir == 0 ? ib : ob;
        for (size_t i = 0; i < v.size(); i++) {
            bb[i].numChannels = v[i].channels;
            bb[i].silenceFlags = 0;
            if (i == 0) {
                bb[i].channelBuffers32 = dir == 0 ? in : out;
            } else {
                for (auto &b : v[i].bufs) std::fill(b.begin(), b.end(), 0.f);  // aux busses: silence
                bb[i].channelBuffers32 = v[i].ptrs.data();
            }
        }
    }
    ProcessContext ctx{};
    ctx.state = ProcessContext::kContTimeValid;  // transport stopped, no tempo / position in music
    ctx.sampleRate = x->rate;
    ctx.projectTimeSamples = t;
    ctx.continousTimeSamples = t;
    ProcessData d;
    d.processMode = kOffline;
    d.symbolicSampleSize = kSample32;
    d.numSamples = n;
    // a zero-sample call is a parameter flush: no audio busses (VST3 IAudioProcessor::process documentation)
    d.numInputs = n == 0 ? 0 : (int32)ib.size();
    d.numOutputs = n == 0 ? 0 : (int32)ob.size();
    d.inputs = n == 0 || ib.empty() ? nullptr : ib.data();
    d.outputs = n == 0 || ob.empty() ? nullptr : ob.data();
    d.inputParameterChanges = &x->inChanges;
    d.outputParameterChanges = &x->outChanges;
    d.inputEvents = &x->inEvents;
    d.outputEvents = &x->outEvents;
    d.processContext = &ctx;
    return x->proc->process(d);
}

uint32_t ev3_latency(ev3_inst *x) { return x->proc->getLatencySamples(); }
uint32_t ev3_tail(ev3_inst *x) { return x->proc->getTailSamples(); }
int32_t ev3_restart_flags(ev3_inst *x) { return x->handler.restart; }

}  // extern "C"
#endif
