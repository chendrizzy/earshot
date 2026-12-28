"""earshot CLI: same engine as the MCP server, JSON on stdout.

  earshot [--client NAME] <command> ...   (lease holder name; default $EARSHOT_CLIENT or earshot-cli)
  earshot apps
  earshot capture [--app NAME|system] [--pid N] [--seconds S] [--mute] [--allow-system-mute]
  earshot analyze <clip_id|file> [--start S] [--end S] [--switch T ...] [--mask-click-period P] [--layout L] [--channels 0,1]
  earshot compare <a> <b> [--a-start S] [--a-end S] [--b-start S] [--b-end S] [--resample-to HZ] [--layout L] [--channels 0,1] [--null]
  earshot render <type:subtype:manu|bundle> [--mode info|render|matrix] [--params JSON] [--block N|variable] [--rate R]
                 [--claims-file F] [--claim-id ID] [--emit-evidence JSONL]
  earshot claims verify <ledger.json> --records <jsonl> [--records ...]      earshot claims adapters
  earshot spectrum <clip_id|file> [--mode spectrum|peaks|tilt|hum|noise_floor|spectrogram|pitch|wow_flutter] [--start S]
                   [--end S] [--channels 0,1] [--nperseg N] [--band-hz LO,HI] [--prominence-db DB] [--fmin HZ] [--fmax HZ]
                   [--carrier-hz HZ] [--window-s S] [--mains-hz 50|60]
  earshot response [--mode sweep|noise|impulse|program] [--dut clips|stimulus|loopback|plugin] [--input C] [--output C]
                   [--plugin P] [--params JSON] [--rate R] [--block N] [--matrix none|reduced|full] [--level-dbfs L]
                   [--sweep-s S]
  earshot distortion [--mode thd|thdn|smpte|ccif|alias|sweep_harmonics] [--dut ...] [--output C] [--input C]
                     [--plugin P] [--params JSON] [--rate R] [--levels -60,-20,-1] [--freqs F,..] [--band-hz LO,HI]
  earshot sources [apps|devices|tabs]      earshot streams      earshot permissions
  earshot open <source> [--ring-s S] [--mute] [--allow-system-mute] [--mode hook|tabcapture]      earshot close <stream_id>
  earshot snap <stream_id> (--last S | --from T --to T)      earshot record <stream_id> <seconds>
  earshot many <source> [<source> ...] [--seconds S] [--mute] [--allow-system-mute] [--mode hook|tabcapture]
  earshot wait <stream_id> [--until sound|silence] [--threshold-db DB] [--hold-s S] [--timeout-s S]
  earshot levels <stream_id> [--window-s S]      earshot route-tab <tab> [device label]
  earshot play <device> <clip|file> [--allow-default]
  earshot events [--after N] [--epoch E] [--limit N] [--categories process,device,stream,tab]
  earshot diagnose <stream_id> [--window-s S] [--threshold-db DB]
  earshot activity [--client-filter NAME] [--tool TOOL] [--limit N]
  earshot daemon start|stop|status

--mute on `app:<bundle>` / `--app <bundle>` mutes the WHOLE bundle (all its processes, later ones too); `pid:` and tab
sources mute narrowly. Sources: system, system-except:<pid|app>[,...], app:, pid:, device:, tab:. Silence in dB is null.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import activity, core


def _up(daemon) -> bool:
    try:
        daemon.call("ping", autostart=False)
        return True
    except core.EarshotError:
        return False


def main() -> None:
    p = argparse.ArgumentParser(prog="earshot")
    p.add_argument("--client", help="lease holder name (default $EARSHOT_CLIENT, else earshot-cli); a name ending in "
                                    ":<pid> is dropped when that pid exits, any other lives until close or the lease TTL")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("apps")
    c = sub.add_parser("capture")
    c.add_argument("--app", default="system")
    c.add_argument("--pid", type=int)
    c.add_argument("--seconds", type=float, default=5.0)
    c.add_argument("--mute", action="store_true", help="--app <bundle> mutes the whole bundle; --pid narrowly")
    c.add_argument("--allow-system-mute", action="store_true")
    a = sub.add_parser("analyze")
    a.add_argument("clip")
    a.add_argument("--start", type=float)
    a.add_argument("--end", type=float)
    a.add_argument("--switch", type=float, action="append", help="clip time of a known switch (repeatable)")
    a.add_argument("--mask-click-period", type=float)
    chans = lambda v: [int(c) for c in v.split(",")]  # noqa: E731
    a.add_argument("--layout", help='BS.1770 channel layout, e.g. "5.1"')
    a.add_argument("--channels", type=chans, help="0-based channel indices to measure, e.g. 4,5")
    cp = sub.add_parser("compare")
    cp.add_argument("a")
    cp.add_argument("b")
    for k in ("a-start", "a-end", "b-start", "b-end"):
        cp.add_argument(f"--{k}", type=float)
    cp.add_argument("--resample-to", type=int, help="resample clips at another rate to this rate (opt-in; labelled in the result)")
    cp.add_argument("--layout", help='BS.1770 channel layout for both sides, e.g. "5.1"')
    cp.add_argument("--channels", type=chans, help="0-based channel indices measured on both sides, e.g. 4,5")
    cp.add_argument("--null", action="store_true", help="add the null test (fitted and unfitted residual)")
    sp = sub.add_parser("spectrum", help="analyze_spectrum: spectrum|peaks|tilt|hum|noise_floor|spectrogram|pitch|wow_flutter")
    sp.add_argument("clip")
    sp.add_argument("--mode", default="spectrum", choices=["spectrum", "peaks", "tilt", "hum", "noise_floor",
                                                            "spectrogram", "pitch", "wow_flutter"])
    sp.add_argument("--start", type=float)
    sp.add_argument("--end", type=float)
    sp.add_argument("--channels", type=chans, help="0-based channel indices, e.g. 0,1")
    sp.add_argument("--nperseg", type=int)
    sp.add_argument("--band-hz", type=lambda v: [float(c) for c in v.split(",")], help="tilt band, e.g. 100,10000")
    sp.add_argument("--prominence-db", type=float)
    sp.add_argument("--fmin", type=float)
    sp.add_argument("--fmax", type=float)
    sp.add_argument("--carrier-hz", type=float, help="wow_flutter test tone, e.g. 3150")
    sp.add_argument("--window-s", type=float, help="hum analysis window (3-5 s)")
    sp.add_argument("--mains-hz", type=float, help="hum: 50 or 60 if known (default: auto)")
    rp = sub.add_parser("render", help="render_plugin: offline AU/CLAP/VST3 render, info|render|matrix")
    rp.add_argument("plugin", help='"type:subtype:manufacturer", a .component path, a .clap path (#id or #index) or a .vst3 path (#class name, id or index)')
    rp.add_argument("--mode", default="info", choices=["info", "render", "matrix"])
    rp.add_argument("--input", help="clip id or file (rendered at its own rate)")
    rp.add_argument("--rate", type=int, default=48000)
    rp.add_argument("--block", default="512", help='int or "variable"')
    rp.add_argument("--params", type=json.loads, help='JSON {"address|identifier": value}')
    rp.add_argument("--events", type=json.loads, help='JSON [{"sample", "param", "value", "ramp", "mode"}]')
    rp.add_argument("--matrix", default="reduced", choices=["reduced", "full"])
    rp.add_argument("--stimulus", default="noise", choices=["noise", "impulse", "sine"])
    rp.add_argument("--seconds", type=float, default=2.0)
    rp.add_argument("--channels-n", type=int, default=2, dest="nch")
    rp.add_argument("--seed", type=int, default=0)
    rp.add_argument("--variable-seed", type=int, default=1)
    rp.add_argument("--expect-delay-s", type=float, default=0.0)
    rp.add_argument("--allow-protected", action="store_true")
    rp.add_argument("--timeout-s", type=float, default=300)
    rp.add_argument("--claims-file", help="earshot.claim/1 JSON/JSONL: attach verdicts for this record's subject")
    rp.add_argument("--claim-id")
    rp.add_argument("--emit-evidence", help="append the record (and verdicts) to this JSONL file")
    floats = lambda v: [float(c) for c in v.split(",")]  # noqa: E731
    for name, modes in (("response", ["sweep", "noise", "impulse", "program"]),
                        ("distortion", ["thd", "thdn", "smpte", "ccif", "alias", "sweep_harmonics"])):
        mp = sub.add_parser(name, help=f"measure_{name}: {'|'.join(modes)}")
        mp.add_argument("--mode", default=modes[0], choices=modes)
        mp.add_argument("--dut", default="clips", choices=["clips", "stimulus", "loopback", "plugin"])
        mp.add_argument("--input")
        mp.add_argument("--output")
        mp.add_argument("--plugin")
        mp.add_argument("--params", type=json.loads)
        mp.add_argument("--rate", type=int, default=48000)
        mp.add_argument("--block", default="512", help='int or "variable"')
        mp.add_argument("--sweep-s", type=float, default=4.0)
        mp.add_argument("--device", default="BlackHole 16ch")
        mp.add_argument("--allow-protected", action="store_true")
        if name == "response":
            mp.add_argument("--matrix", default="none", choices=["none", "reduced", "full"])
            mp.add_argument("--level-dbfs", type=float, default=-20.0)
            mp.add_argument("--seconds", type=float, default=10.0)
            mp.add_argument("--expect-delay-s", type=float, default=0.0)
        else:
            mp.add_argument("--levels", type=floats)
            mp.add_argument("--freqs", type=floats)
            mp.add_argument("--seconds", type=float, default=2.0)
            mp.add_argument("--band-hz", type=floats)
    cl = sub.add_parser("claims", help="claim verdicts (earshot.claim/1 -> earshot.verdict/1)")
    clsub = cl.add_subparsers(dest="claims_cmd", required=True)
    cv = clsub.add_parser("verify", help="one verdict per obligation of a ledger")
    cv.add_argument("ledger", help='JSON {"obligations": [{"obligation_id", "claim"}]} or a list of claims')
    cv.add_argument("--records", required=True, action="append", help="JSONL of earshot.measurement/1 (repeatable)")
    clsub.add_parser("adapters", help="the adapter registry (adapters.json)")
    sub.add_parser("sources").add_argument("kind", nargs="?", choices=["apps", "devices", "tabs"])
    sub.add_parser("streams")
    sub.add_parser("permissions")
    o = sub.add_parser("open")
    o.add_argument("source")
    o.add_argument("--ring-s", type=float, default=30)
    o.add_argument("--mute", action="store_true", help="app: mutes the whole bundle; pid:/tab narrowly")
    o.add_argument("--allow-system-mute", action="store_true", help="needed for --mute on system (silences the whole Mac)")
    o.add_argument("--mode", choices=["hook", "tabcapture"])
    sub.add_parser("close").add_argument("stream_id", type=int)
    sn = sub.add_parser("snap")
    sn.add_argument("stream_id", type=int)
    sn.add_argument("--last", type=float)
    sn.add_argument("--from", dest="from_unix", type=float)
    sn.add_argument("--to", dest="to_unix", type=float)
    r = sub.add_parser("record")
    r.add_argument("stream_id", type=int)
    r.add_argument("seconds", type=float)
    m = sub.add_parser("many")
    m.add_argument("sources", nargs="+")
    m.add_argument("--seconds", type=float, default=5.0)
    m.add_argument("--mute", action="store_true", help="mute each source except system (unless --allow-system-mute)")
    m.add_argument("--allow-system-mute", action="store_true")
    m.add_argument("--mode", choices=["hook", "tabcapture"])
    w = sub.add_parser("wait")
    w.add_argument("stream_id", type=int)
    w.add_argument("--until", choices=["sound", "silence"], default="sound")
    w.add_argument("--threshold-db", type=float, default=-50)
    w.add_argument("--hold-s", type=float, default=0.2)
    w.add_argument("--timeout-s", type=float, default=30)
    lv = sub.add_parser("levels")
    lv.add_argument("stream_id", type=int)
    lv.add_argument("--window-s", type=float, default=0.4)
    rt = sub.add_parser("route-tab")
    rt.add_argument("tab")
    rt.add_argument("device_label", nargs="?", help="omit to reset (kept when only gain/pan/forget/list are given)")
    rt.add_argument("--gain-pct", type=float, help="0..400, 100 = unchanged")
    rt.add_argument("--pan", type=float, help="-1 (left) .. +1 (right)")
    rt.add_argument("--remember", action="store_true", help="save the device for the tab's origin")
    rt.add_argument("--forget", action="store_true", help="clear the tab origin's saved device")
    rt.add_argument("--list", action="store_true", help="list saved origin -> device")
    ac = sub.add_parser("activity", help="recent entries of the per-client activity log")
    ac.add_argument("--client-filter", help="only this client's entries (default: all clients)")
    ac.add_argument("--tool", help="only this tool, e.g. open_stream")
    ac.add_argument("--limit", type=int, default=50)
    pl = sub.add_parser("play")
    pl.add_argument("device")
    pl.add_argument("clip")
    pl.add_argument("--allow-default", action="store_true")
    ev = sub.add_parser("events")
    ev.add_argument("--after", type=int, default=0, help="after_seq: the next_after_seq of the last call")
    ev.add_argument("--epoch", help="the epoch of the last call (omit on the first call: resync + snapshot)")
    ev.add_argument("--limit", type=int, default=200)
    ev.add_argument("--categories", type=lambda v: v.split(","), help="comma list of process,device,stream,tab")
    dg = sub.add_parser("diagnose")
    dg.add_argument("stream_id", type=int)
    dg.add_argument("--window-s", type=float, default=1.0)
    dg.add_argument("--threshold-db", type=float, default=-60)
    sub.add_parser("daemon").add_argument("action", choices=["start", "stop", "status"])
    args = p.parse_args()
    # Every CLI command is a short process (often under `uv run` or a throwaway shell), so a CLI lease is a NAME,
    # not a pid: it lives until `close` or EARSHOT_LEASE_TTL_S (900 s) without use, and `open` then `snap` work across
    # separate invocations. --client / EARSHOT_CLIENT give separate holders (e.g. one per agent).
    if args.client:
        os.environ["EARSHOT_CLIENT"] = args.client
    os.environ.setdefault("EARSHOT_CLIENT", "earshot-cli")
    try:
        if args.cmd == "activity":
            out = activity.read(args.client_filter, args.tool, args.limit)
        elif args.cmd == "apps":
            out = {"apps": core.list_apps()}
        elif args.cmd == "capture":
            out = activity.call("capture_app_audio", core.capture, args.app, args.seconds, args.pid, args.mute, args.allow_system_mute)
        elif args.cmd == "sources":
            out = core.list_sources(args.kind)
        elif args.cmd == "streams":
            out = core.streams()
        elif args.cmd == "permissions":
            out = core.permissions()
        elif args.cmd == "open":
            out = activity.call("open_stream", core.open_stream, args.source, args.ring_s, args.mute, args.mode,
                                args.allow_system_mute)
        elif args.cmd == "close":
            out = activity.call("close_stream", core.close_stream, args.stream_id)
        elif args.cmd == "snap":
            out = activity.call("snapshot_stream", core.snapshot, args.stream_id, args.last, args.from_unix, args.to_unix)
        elif args.cmd == "record":
            out = activity.call("record_stream", core.record_stream, args.stream_id, args.seconds)
        elif args.cmd == "many":
            out = activity.call("capture_many", core.capture_many, args.sources, args.seconds, args.mute, mode=args.mode,
                                allow_system_mute=args.allow_system_mute)
        elif args.cmd == "wait":
            out = core.wait_for(args.stream_id, args.until, args.threshold_db, args.hold_s, args.timeout_s)
        elif args.cmd == "levels":
            out = core.levels(args.stream_id, args.window_s)
        elif args.cmd == "route-tab":
            out = activity.call("route_tab", core.route_tab, args.tab, args.device_label, args.gain_pct, args.pan,
                                args.remember, args.forget, args.list)
        elif args.cmd == "events":
            out = core.events(args.after, args.epoch, args.limit, args.categories)
        elif args.cmd == "diagnose":
            out = core.diagnose(args.stream_id, args.window_s, args.threshold_db)
        elif args.cmd == "play":
            out = activity.call("play_to_device", core.play_to_device, args.device, args.clip, args.allow_default)
        elif args.cmd == "daemon":
            from . import daemon
            if args.action == "start":
                daemon.ensure_daemon()
                out = {"running": True, **daemon.call("ping", autostart=False)}
            elif args.action == "stop":
                try:
                    out = daemon.call("shutdown", autostart=False)
                except core.EarshotError:
                    out = {"running": False}
            else:
                out = ({"running": True, **(r := daemon.call("ping", autostart=False)),
                        "binary_matches": daemon.binary_matches(r.get("binary_id"))} if _up(daemon) else {"running": False})
        elif args.cmd == "render":
            from .render import render_plugin
            out = render_plugin(args.plugin, mode=args.mode, input=args.input, rate=args.rate,
                                block=int(args.block) if args.block.isdigit() else args.block, params=args.params,
                                events=args.events, matrix=args.matrix, stimulus_kind=args.stimulus,
                                seconds=args.seconds, channels=args.nch, seed=args.seed,
                                variable_seed=args.variable_seed, expect_delay_s=args.expect_delay_s,
                                allow_protected=args.allow_protected, timeout_s=args.timeout_s,
                                claims_file=args.claims_file, claim_id=args.claim_id, emit_evidence=args.emit_evidence)
        elif args.cmd in ("response", "distortion"):
            from . import measure
            kw = dict(mode=args.mode, dut=args.dut, input=args.input, output=args.output, plugin=args.plugin,
                      params=args.params, rate=args.rate, block=int(args.block) if args.block.isdigit() else args.block,
                      sweep_s=args.sweep_s, seconds=args.seconds, device=args.device,
                      allow_protected=args.allow_protected)
            if args.cmd == "response":
                out = measure.measure_response(matrix=args.matrix, level_dbfs=args.level_dbfs,
                                               expect_delay_s=args.expect_delay_s, **kw)
            else:
                out = measure.measure_distortion(levels=args.levels, freqs=args.freqs, band_hz=args.band_hz, **kw)
        elif args.cmd == "claims":
            from . import claims
            if args.claims_cmd == "adapters":
                out = {"adapters": claims.capabilities()}
            else:
                recs = [r for f in args.records for r in claims.read_records(f)]
                out = {"verdicts": claims.verify_ledger(json.loads(open(args.ledger).read()), recs),
                       "records_read": len(recs)}
        elif args.cmd == "spectrum":
            from .spectrum import analyze_spectrum
            out = analyze_spectrum(args.clip, mode=args.mode, start_s=args.start, end_s=args.end, channels=args.channels,
                                   nperseg=args.nperseg, band_hz=args.band_hz, prominence_db=args.prominence_db,
                                   fmin=args.fmin, fmax=args.fmax, carrier_hz=args.carrier_hz, window_s=args.window_s,
                                   mains_hz=args.mains_hz)
        elif args.cmd == "compare":
            out = core.compare_clips(args.a, args.b, args.a_start, args.a_end, args.b_start, args.b_end, args.resample_to,
                                     layout=args.layout, channels=args.channels, null=args.null)
        else:
            out = core.analyze_clip(args.clip, args.start, args.end, args.switch, args.mask_click_period,
                                    layout=args.layout, channels=args.channels)
    except (core.EarshotError, ValueError, OSError) as e:  # ValueError/OSError: unreadable file, refused channel layout
        print(core.to_json({"ok": False, "error": str(e) if isinstance(e, core.EarshotError) else f"{type(e).__name__}: {e}"}))
        sys.exit(1)
    print(core.to_json({"ok": True, **out}, indent=1))


if __name__ == "__main__":
    main()
