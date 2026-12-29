"""earshot MCP server (stdio): lets an agent capture macOS audio and get measured facts back."""
from __future__ import annotations

import subprocess

from mcp.server import MCPServer

from . import activity, core, ledger, measure, mixer, render, spectrum
from .analysis import NOT_MEASURED

mcp = MCPServer(
    "earshot",
    instructions=(
        "Capture audio playing on this Mac (one app or the whole system) and get measured facts about the captured "
        "signal: loudness (LUFS, LRA), true peak (and true_peak_overs), levels (DC, noise floor, crest), clipping runs, "
        "clicks (with a buffer-sized click train named under clicks.train), dropouts, level steps, stereo width and L/R "
        "polarity, flams (flams.delayed_copy is the claim: a delayed copy of the signal with its gap, strength and "
        "comb-filter verdict; double_attacks are musical double hits, not a fault), crossfade bumps, A/B differences. "
        "Not measured (analyze_clip returns this list as `not_measured`): " + "; ".join(NOT_MEASURED) + ". "
        "Each detector's `rule` says what it measures and on which material it was calibrated, and 'count: 0' "
        "means nothing above that rule; a detector can still false-alarm on clean program material (see its rule). "
        "Captures are not sample-exact (use offline bounces for null tests). Every clip carries capture_holes "
        "[{at_s, dur_ms, kind: gap|splice|loss|reanchor|format, scope: stream|source}], time_reference ('presentation': when the audio is heard "
        "at the output) with latency_ms, channels, downmixed_from and channels_dropped; detector events overlapping a "
        "scope 'stream' hole (+5 ms) are listed under capture_artefacts, not counted; a scope 'source' hole (one sub-source of a tab "
        "was omitted or late, the mix stayed continuous) is reported as sources_missing and does not reduce counts. "
        "A mixdown (downmixed_from set) carries absolute_level_valid: false: its levels are not the source's. "
        "A null field is unknown, not zero. dB values are null for silence. "
        "Audio stays on this Mac. One-shot flow: list_audio_apps -> capture_app_audio -> analyze_clip / compare_clips. "
        "Many sources at once (apps, system, audio devices, browser tabs): list_sources -> capture_many (same time window, "
        "one clip per source: give each agent its own clip) or open_stream -> snapshot_stream (past audio) / "
        "record_stream (future audio) / wait_for_sound -> close_stream. Streams are shared and leased; always close what you open. "
        "A stream reads silent and you do not know why: diagnose_stream (first failing check = cause, with a remedy). "
        "To follow changes (apps starting/stopping output, devices, default output, stream holes, rebuilds, tabs) without "
        "polling everything: watch_events with the epoch and next_after_seq it returns; resync_required brings a snapshot. "
        "capture_many returns one entry per source: a clip, or {source, error} when that source failed (the others still come back); "
        "clips at different sample rates are labelled (mixed_rates) and compare_clips needs resample_to for them. "
        "A source with no audio playing returns silence (quiet_frames), not an error; a clip with warning_short is shorter than asked. "
        "To test with a known signal without being heard: play_to_device(device, clip) into a virtual device such as "
        "BlackHole 16ch while capturing device:BlackHole 16ch (the default output is refused unless allow_default). "
        "Never mute an app you did not start yourself; muting system needs allow_system_mute, and muting app:<bundle> mutes "
        "that app's whole bundle (pid: and tab sources mute narrowly). "
        "Sources: system, system-except:<pid|app>[,...] (everything except those processes, e.g. minus your own TTS or "
        "minus the browser whose tabs you capture separately), app:<bundle id|name>, pid:<n>, device:<uid|name>, "
        "tab:<browser>:<tab>. check_permissions tells whether System Audio Recording is granted without recording. "
        "render_plugin renders an Audio Unit, CLAP or VST3 plugin offline (sample-exact, nothing played or installed, no auval) and runs the "
        "block-size / sample-rate matrix with per-cell flags. measure_response (sweep|noise|impulse|program) and "
        "measure_distortion (thd|thdn|smpte|ccif|alias|sweep_harmonics) measure a device: a clip pair, a BlackHole "
        "loopback or an Audio Unit rendered offline. "
        "mix_state / mix_set / mix_effect drive SoundBoard's mixer (Debug build's dev socket) and verify each change "
        "by listening: outcome verified | mismatch | unverifiable | changed_by_other_writer."
    ),
)


def _run(fn, *a, **kw) -> str:
    try:
        return core.to_json({"ok": True, **fn(*a, **kw)})
    except core.EarshotError as e:
        return core.to_json({"ok": False, "error": str(e)})
    except subprocess.TimeoutExpired:
        return core.to_json({"ok": False, "error": (
            "A helper timed out and gave no result. Answer the System Audio Recording prompt if macOS showed one. "
            "Or open System Settings > Privacy & Security > Screen & System Audio Recording and allow Earshot. "
            "Then try the capture again.")})
    except subprocess.SubprocessError as e:
        return core.to_json({"ok": False, "error": (
            f"A helper failed ({type(e).__name__}: {e}). Answer the System Audio Recording prompt if macOS showed one.")})
    except (ValueError, OSError) as e:  # e.g. a file soundfile cannot read, a measurement the analysis refuses
        return core.to_json({"ok": False, "error": f"{type(e).__name__}: {e}"})


@mcp.tool()
def list_audio_apps(playing_only: bool = True) -> str:
    """List processes that Core Audio sees. playing=true means the app is sending audio right now."""
    try:
        apps = core.list_apps()
    except core.EarshotError as e:
        return core.to_json({"ok": False, "error": str(e)})
    if playing_only:
        apps = [a for a in apps if a["playing"]]
    return core.to_json({"ok": True, "apps": apps})


@mcp.tool()
def capture_app_audio(app: str = "system", seconds: float = 5.0, pid: int | None = None, mute: bool = False,
                      allow_system_mute: bool = False, client: str | None = None) -> str:
    """Record audio from one app or the whole system for `seconds` (max 600). Start playback first.

    app: bundle id (com.ableton.live), app name (Music), or "system". pid: pick one process exactly.
    mute: silence the app on the speakers while recording, only while the tap is read (muted_when_tapped; default
    false, you keep hearing it). With app= it covers
    the WHOLE bundle (every process of that app, e.g. all of Chrome); only pid= mutes one process narrowly. mute on
    "system" is refused unless allow_system_mute=true (it silences everything the owner hears).
    Returns clip_id for analyze_clip, capture health (capture_holes with scope stream|source, digital-silence ratio, capture_timeline_gaps),
    time_reference/latency_ms, channels/downmixed_from/channels_dropped, and
    first_frame_unix: wall-clock time of the clip's first sample (clip time = your_time - first_frame_unix).
    """
    return _run(activity.call, "capture_app_audio", core.capture, app=app, seconds=seconds, pid=pid, mute=mute,
                allow_system_mute=allow_system_mute, client=client)


@mcp.tool()
def analyze_clip(clip: str, start_s: float | None = None, end_s: float | None = None,
                 switch_times_s: list[float] | None = None, mask_click_period_s: float | None = None,
                 layout: str | None = None, channels: list[int] | None = None) -> str:
    """Measured facts for a clip_id from capture_app_audio, or for any audio file path (see each detector's rule).

    Returns loudness (integrated LUFS, LRA, true peak and true_peak_overs), levels (per-channel peak/RMS, DC,
    noise floor, crest; levels.dc.steady_dbfs is the steady offset the DC verdict uses, levels.crest_rule says how crest
    is defined), largest loudness steps (1.5 s before vs after), clipping runs, clicks (with times; clicks.count_meaning
    says what the count counts, and clicks.train {period_frames, period_s, count, phase_frames, buffer_sized} names a
    periodic click train, e.g. one click per audio buffer), dropouts (with times and length), stereo (correlation,
    side-to-mid, L/R polarity), flams, and level_bumps (short gain bumps/dips such as a crossfade; needs a steady
    tone or noise). flams.delayed_copy {gap_ms, evidence, strength, isolation, copy_db or share_of_attacks, verdict,
    first_notch_hz} is the claim: a delayed copy of the signal (null when none). flams.pairs/events are the onsets
    where that copy is heard (0 unless delayed_copy is set). flams.double_attacks are musical double hits, NOT a fault
    (about 150/min on clean program material).
    `not_measured` lists what these facts do not cover: read it before treating a quiet result as clean.
    Events overlapping a scope 'stream' capture hole (+5 ms) are listed under capture_artefacts, not in the counts.
    A scope 'source' hole (one sub-source of a tab omitted or late, mix continuous) is listed under sources_missing
    with a warning; the counts are not reduced. A mixdown capture carries absolute_level_valid: false.
    Use start_s/end_s to zoom into part of a clip.
    switch_times_s: clip times of known switches (A/B, mode). Adds "switches": per time the level step,
    any bump above both sides / dip below both sides, and the smallest change visible there. Map your own
    log times to clip time with capture_app_audio's first_frame_unix.
    mask_click_period_s: the test signal's own click-train period; clicks on that grid move to
    clicks.expected and leave the count.
    layout: the channel layout when known ("5.1", "7.1", ...) for BS.1770 surround weights; without it every
    channel weighs 1 (loudness.channel_weights says which was used).
    channels: 0-based channel indices to measure, e.g. [4, 5] for inputs 5-6 of a 16-ch device; the result lists
    channels_measured and stereo.channels. layout must fit the selection.
    """
    return _run(core.analyze_clip, clip, start_s=start_s, end_s=end_s, switch_times_s=switch_times_s,
                mask_click_period_s=mask_click_period_s, layout=layout, channels=channels)


@mcp.tool()
def compare_clips(a: str, b: str, a_start_s: float | None = None, a_end_s: float | None = None,
                  b_start_s: float | None = None, b_end_s: float | None = None,
                  resample_to: int | None = None, layout: str | None = None,
                  channels: list[int] | None = None, null: bool = False) -> str:
    """A/B: how B differs from A, as measured (level, peak, dynamics, width, band balance, offset, polarity; not
    distortion, noise character or aliasing).

    a, b: clip_ids or file paths; may be the same clip with different time ranges (capture once,
    toggle A/B, compare the two stretches). Returns loudness delta (LU; "matched" only within 0.1 LU, then
    0.5 / 1.0 LU audibility steps), match_gain_db_for_b (always the lead), true-peak delta; content offset_ms by plain
    normalised cross-correlation per channel (+-500 ms, sub-sample; offset_ms positive = B is later) and polarity ('inverted', 'L inverted',
    'R inverted'); similarity (low = different material, offset and polarity withheld, deltas not meaningful);
    a.crest_db / b.crest_db (sample peak over RMS, DC removed, max over channels) and delta.dynamics {crest_db, lra_lu,
    plr_db, short_term_max_lufs, momentary_max_lufs}, from the same loudness measurement as analyze_clip; delta.stereo per band low/mid/high
    (correlation, side_to_mid_db, mono_sum_loss_db: positive = dB lost in the mono sum); tonal balance: the change
    per band (7 bands) after removing the one broadband gain (median of the third-octave deltas), with
    band_reference_gain_db (bands_db + it = the raw change) and delta.band_reference: 'none' (raw B-A, an octave was
    unchanged) or 'median' (the median third-octave gain was removed). Clips from different mixdowns (downmixed_from
    or upmixed_from differs) get no absolute level verdict (level_comparable: false), and the result says why.
    layout: BS.1770 channel layout for both sides' loudness ("5.1", "7.1", ...). channels: 0-based channel indices
    measured on both sides (as analyze_clip).
    Clips at different sample rates are refused unless resample_to (Hz) is given; each side at another rate is then
    resampled (band-limited) and `resampled` lists {side, from, to, method}.
    null: also return `null`: B minus A after integer-lag alignment and one least-squares gain. `unfitted` (B - A, no
    gain or polarity fit; the verdict uses it) and `fitted` (B - g*A) residuals as dBFS and db_below_a, fitted_gain(_db),
    fitted_polarity, fitted_delay_samples (sub-sample; the fraction is NOT removed, subsample_floor_db_below_a says
    what it leaves), third-octave bands (residual minus A, Welch), a 100 ms level_curve (an artifact file past 60 s)
    and offset_vs_time (1 s windows). Refused below similarity 0.3. Captures are not sample-exact: their null is
    labelled "alignment floor, not a true null"; offline bounces/renders give a valid null. Never a pass/fail.
    """
    return _run(core.compare_clips, a, b, a_start_s=a_start_s, a_end_s=a_end_s,
                b_start_s=b_start_s, b_end_s=b_end_s, resample_to=resample_to, layout=layout, channels=channels,
                null=null)


@mcp.tool()
def analyze_spectrum(clip: str, mode: str = "spectrum", start_s: float | None = None, end_s: float | None = None,
                     channels: list[int] | None = None, nperseg: int | None = None, band_hz: list[float] | None = None,
                     prominence_db: float | None = None, fmin: float | None = None, fmax: float | None = None,
                     carrier_hz: float | None = None, window_s: float | None = None,
                     mains_hz: float | None = None) -> str:
    """Fourier-family facts about one clip id or audio file. mode (each result carries floor.rule = what it measures
    and the material it was validated on, plus not_measured; raw curves are artifact files [{name, path, sha256}],
    the reply holds third-octave or decimated data; channels are averaged in power):
    - spectrum: Welch PSD (Hann), total_power_dbfs and third-octave bands (psd_db_per_hz, power_dbfs).
    - peaks: tonal peaks (freq_hz, amplitude_dbfs peak-sine convention, prominence_db >= prominence_db, default 10).
    - tilt: spectral slope slope_db_per_oct (+- slope_se) over band_hz (default [100, 10000]); pink -3.01, white 0.
    - hum: 50/60 Hz mains comb (f0_hz, mains_hz, comb_excess_db per mains, harmonics with amplitude_dbfs and
      above_neighbours_db); mains_hz 50/60 if known (default: the comb with the larger excess; music partials can
      win that on programme material); window_s 3-5 s (default 4); under 2 s of audio -> not_measured.
    - noise_floor: median_floor (stationary noise) and floor_in_gaps (mean of the quietest 10 % of segments: on music
      this is the floor between notes; null when the gaps are digital silence), unweighted.
    - spectrogram: STFT PNG artifact (log frequency axis, top row = highest), shape, time axis and the ridge
      (loudest frequency per frame, decimated).
    - pitch: YIN f0 (fmin/fmax, default 50-2000 Hz): f0_median_hz, cents_re_a440, voiced_fraction, track (decimated).
      One f0 per frame: polyphonic material is not measured.
    - wow_flutter: unweighted (no IEC 60386 weighting) speed variation of a steady tone or held note: carrier_hz
      (default: the strongest peak; give it, e.g. 3150, for speed_error_pct), wow_rms_pct (< 4 Hz), flutter_rms_pct
      (4-200 Hz; narrowed when another partial is near the carrier), peak_deviation_pct, drift_hz_per_s and lfo
      {rate_hz, deviation_pct}.
    Bands above 0.95 * Nyquist are not measured (e.g. 24 kHz Bluetooth call-mode captures stop at 11.4 kHz).
    Capture holes (scope stream, +-5 ms) are cut out first. Never a pass/fail."""
    return _run(spectrum.analyze_spectrum, clip, mode=mode, start_s=start_s,
                end_s=end_s, channels=channels, nperseg=nperseg, band_hz=band_hz, prominence_db=prominence_db,
                fmin=fmin, fmax=fmax, carrier_hz=carrier_hz, window_s=window_s, mains_hz=mains_hz)


@mcp.tool()
def describe_tone(clip: str, start_s: float | None = None, end_s: float | None = None, kind: str = "mix",
                  reference: str | None = None, ref_start_s: float | None = None, ref_end_s: float | None = None,
                  words: list[str] | None = None, use_clap: bool = True) -> str:
    """Tone words a mix engineer would use (harsh, muddy, boxy, boomy, thin, sibilant, airy, bright/dark, lo-fi...)
    for a clip_id or audio file, from two independent layers:
    measured: band levels against the clip's own spectral tilt (kind="mix"), or against a `reference` clip of the
    same kind of source (best for one instrument: "this vocal vs a vocal that sounds right"). Numbers in dB.
    heard: a CLAP audio-text model's 0..1 lean per word vs its opposite (warm/cold, dry/roomy, distorted/clean,
    punchy, compressed, ...). Opinion, not measurement: trust words both layers agree on.
    kind="instrument" without a reference returns band numbers but no words (a piano's natural shape is not a fault).
    words: limit `heard` to these words. use_clap=false skips the model (first call loads it, ~1-2 s after download).
    """
    return _run(core.describe_tone, clip, start_s=start_s, end_s=end_s, kind=kind, reference=reference,
                ref_start_s=ref_start_s, ref_end_s=ref_end_s, words=words, use_clap=use_clap)


@mcp.tool()
def judgment_ledger(action: str, a: str | None = None, b: str | None = None, owner_words: str | None = None,
                    calls: dict[str, str] | None = None, preference: str | None = None,
                    context: str | None = None) -> str:
    """Owner A/B verdicts next to earshot's metrics, so Claude's metric-based audio calls can be checked against
    the owner's ears. Claude cannot hear: predict FIRST, then let the owner speak, then record.
    action:
    - predict (a, b): Claude's call per word from compare_clips metrics (B minus A): which side has more body,
      warm, mid, presence, forward, bright, air, wide, punch, loud ('a'|'b'|'same', with the dB and the metric).
      Logged with both files' sha256; preference is never predicted (taste is not measured).
    - record (a, b, owner_words, calls, preference, context): the owner's verdict. owner_words: his words,
      verbatim. calls: {word: 'a'|'b'|'same'} = which side has more of it to his ears (airy/open -> air,
      spacious/spread -> wide, full -> body). preference: 'a'|'b'|'same'|null. Stores compare_clips metrics.
      blind: true only if predict ran earlier on the same two files.
    - report: agreement rate per word, blind (predicted first) and retro (predicted after the verdict) apart.
    - replay: recompute every verdict's metrics from its files; lists hash or number changes.
    a, b: file paths or clip_ids. Ledger file: EARSHOT_LEDGER (default ~/Library/Application Support/earshot)."""
    def go():
        if action == "predict":
            return ledger.predict(a, b)
        if action == "record":
            return ledger.record(a, b, owner_words or "", calls=calls, preference=preference, context=context)
        if action == "report":
            return ledger.report()
        if action == "replay":
            return ledger.replay()
        raise ValueError(f"action must be predict, record, report or replay, not {action!r}")
    if action in ("predict", "record") and not (a and b):
        return core.to_json({"ok": False, "error": f"{action} needs a and b"})
    return _run(go)


@mcp.tool()
def render_plugin(plugin: str, mode: str = "info", input: str | None = None, rate: int = 48000,
                  block: int | str = 512, params: dict[str, float] | None = None, events: list[dict] | None = None,
                  matrix: str = "reduced", stimulus: str = "noise", seconds: float = 2.0, channels: int = 2,
                  seed: int = 0, variable_seed: int = 1, expect_delay_s: float = 0.0,
                  allow_protected: bool = False, timeout_s: float = 300, claims_file: str | None = None,
                  claim_id: str | None = None, emit_evidence: str | None = None) -> str:
    """Render an Audio Unit, CLAP or VST3 plugin OFFLINE (AU: AUAudioUnit.renderBlock, renderingOffline; CLAP and VST3:
    process() on one thread, VST3 in kOffline mode; native float32, no dither, sample-exact) in a separate helper process, and test it across block sizes
    and sample rates. Nothing is played or installed; no auval, no component scan, no editor.
    plugin: "type:subtype:manufacturer" (e.g. "aufx:dely:appl" AUDelay, "aufx:pmeq:appl" AUParametricEQ), a
    .component bundle path (the tuple is read from its Info.plist; it must already be registered), or a .clap bundle
    path (CLAP, auto-detected by extension, loaded by path; "#<plugin id>" or "#<index>" picks one plugin of a
    multi-plugin bundle; CLAP events carry no ramp, so ramp > 0 is refused), or a .vst3 bundle path (VST3, auto-detected,
    loaded by path; "#<class name>", "#<class id>" or "#<index>"; params and event values are NORMALIZED 0..1; ramp > 0
    is refused). AAX and VST2 are not hosted. A PACE/iLok bundle is refused unless
    allow_protected, for a plugin the caller explicitly requested. Manufacturer "Ersh" = earshot's in-process test AUs (canaries cbsz
    clik ltcy hang crsh nans; tanh smth rlfo).
    mode:
    - info: parameters (address, identifier, range), reported latency and tail, AU version, maximumFramesToRender.
    - render: one render of `input` (clip id or file, rendered at its own rate; never resampled) or a generated stimulus
      (noise|impulse|sine, `seconds`, `channels`, `seed`) at `rate` with `block` (int or "variable", seeded by
      variable_seed) -> a new clip_id. params {address|identifier: value} are set before allocate; events
      [{sample, param, value, ramp, mode: scheduled|host_step}] automate (scheduled = sample-accurate
      scheduleParameterBlock; host_step = an unramped value set at the start of the block containing `sample`).
    - matrix: reduced (default: blocks 1,2,7,37,512,4096,variable at 48 kHz; 44.1/88.2/96/192 kHz at 512; corners
      1@44.1k, 1@192k, variable@44.1k, variable@192k, 37@192k, 4096@44.1k) or full. The stimulus is regenerated at each
      rate. Per rate: the 4096 config rendered twice first (run-to-run floor; if runs differ: 8 runs, per-third-octave
      max pairwise +3 dB; a floor above -60 dB re signal -> inconclusive_nondeterministic), the 4096 reference and one
      whole-file render (or the record says the reference is 4096 only). Per cell: unaligned residual vs the reference
      against that floor (chunking within_floor | above_floor), lag vs reference (block_dependent_latency at >= 0.5
      sample), measured latency vs reported + expect_delay_s (latency_mismatch beyond 1 sample; declare a delay
      effect's set delay in expect_delay_s), residual_class impulsive | smooth | indeterminate | below_floor (rule in
      result.classifier_rule), nan_or_inf, crash, hang (results, not errors). Never a pass/fail.
    Records are earshot.measurement/1 with subject.sha256 = the plugin binary's sha256 (join key to a reverse-engineering
    tool's target sha256). claims_file: earshot.claim/1 JSON/JSONL (claim_id picks one) -> result.verdicts
    (supported|refuted|inconclusive|not_covered; never supported without coverage). emit_evidence: append record and
    verdicts to that JSONL path. Batch: CLI `earshot claims verify <ledger.json> --records <jsonl>`."""
    return _run(render.render_plugin, plugin, mode=mode, input=input, rate=rate, block=block, params=params,
                events=events, matrix=matrix, stimulus_kind=stimulus, seconds=seconds, channels=channels, seed=seed,
                variable_seed=variable_seed, expect_delay_s=expect_delay_s, allow_protected=allow_protected,
                timeout_s=timeout_s, claims_file=claims_file, claim_id=claim_id, emit_evidence=emit_evidence)


@mcp.tool()
def measure_response(mode: str = "sweep", dut: str = "clips", input: str | None = None, output: str | None = None,
                     plugin: str | None = None, params: dict[str, float] | None = None, rate: int = 48000,
                     block: int | str = 512, matrix: str = "none", level_dbfs: float = -20.0, sweep_s: float = 4.0,
                     f1: float = 20.0, f2: float | None = None, seconds: float = 10.0, seed: int = 0,
                     nperseg: int | None = None, device: str = measure.LOOPBACK_DEVICE, variable_seed: int = 1,
                     expect_delay_s: float = 0.0, allow_protected: bool = False, timeout_s: float = 300) -> str:
    """Frequency response of a device: magnitude, phase, group delay (third-octave inline; raw curves and the IR WAV
    as artifacts with sha256), latency_ms (IR main-energy peak) and constant group delay (median, two separately
    defined numbers), time_invariance, coverage (bands the output did not excite are not_measured). Never a pass/fail.
    mode: sweep (exponential sine sweep, Farina; two identical sweeps nulled for time_invariance; harmonic IR
    advances), noise (H1 = Pxy/Pxx with coherence and per-bin 1-sigma uncertainty; bins whose 2-sigma interval
    exceeds +-1 dB are not_measured), impulse (direct), program (H1 on programme material: a program-dependent
    DESCRIBING FUNCTION, biased by input noise; for a compressor it describes the programme, not the device).
    dut: clips (input = stimulus clip, output = the device's output clip, same rate, channel 0; an earshot stimulus
    carries its layout in its sidecar), stimulus (only write the stimulus clip to play elsewhere), loopback (play into
    `device`, default BlackHole 16ch, a virtual device never heard; capture it; aligned by cross-correlation;
    conditions.loopback.timeline_offset_samples checks the stream's reported latency_ms; the loopback is the floor,
    not a DUT accuracy proof), plugin (render offline through an Audio Unit with render_plugin's helper; reported vs
    measured latency; matrix=reduced|full adds the block/rate matrix: per-cell latency and response difference vs
    the 4096 block in dB per third octave, with render_plugin matrix verdicts, block_dependent_latency judged on the
    unaligned null). Sweeps stop at min(20 kHz, 0.45 fs) (10.8 kHz at 24 kHz); a short sweep_s raises the lowest
    reported band (the linear-IR gate holds 4 periods for magnitude, 18 for group delay). level_dbfs: sweep/impulse
    peak, noise RMS. Clips are never resampled."""
    return _run(measure.measure_response, mode=mode, dut=dut, input=input, output=output, plugin=plugin, params=params,
                rate=rate, block=block, matrix=matrix, level_dbfs=level_dbfs, sweep_s=sweep_s, f1=f1, f2=f2,
                seconds=seconds, seed=seed, nperseg=nperseg, device=device, variable_seed=variable_seed,
                expect_delay_s=expect_delay_s, allow_protected=allow_protected, timeout_s=timeout_s)


def measure_distortion(mode: str = "thd", dut: str = "clips", output: str | None = None, input: str | None = None,
                       plugin: str | None = None, params: dict[str, float] | None = None, rate: int = 48000,
                       block: int | str = 512, levels: list[float] | None = None, freqs: list[float] | None = None,
                       seconds: float = 2.0, sweep_s: float = 4.0, band_hz: list[float] | None = None,
                       device: str = measure.LOOPBACK_DEVICE, allow_protected: bool = False,
                       timeout_s: float = 300) -> str:
    return _run(measure.measure_distortion, mode=mode, dut=dut, output=output, input=input, plugin=plugin,
                params=params, rate=rate, block=block, levels=levels, freqs=freqs, seconds=seconds, sweep_s=sweep_s,
                band_hz=band_hz, device=device, allow_protected=allow_protected, timeout_s=timeout_s)


measure_distortion.__doc__ = (
    "Nonlinear distortion of a device; never a pass/fail. Levels are peak-sine dBFS (0 dBFS = full-scale sine "
    "peak; two tones: the peak of the sum); a DUT run sweeps levels (default -60, -20, -1) and reports a curve; a point "
    "whose tone-free chain noise >= THD is labelled noise_dominated (reads as THD+N). mode:\n"
    "- thd: 997 Hz bin-coherent tone, BH4 main-lobe sums, harmonics below Nyquist (count reported).\n"
    "- thdn: Kaiser spectral notch, 20 Hz-min(20 kHz, fs/2) unweighted, re the fundamental rms.\n"
    "- smpte: 60 Hz + 7 kHz at 4:1, sidebands 7k +- n*60 (n=1..3). ccif: 19 + 20 kHz, f2-f1, f1+f2, 2f1-f2, 2f2-f1 "
    "(needs >= 96 kHz).\n"
    "- alias: incommensurate tone (11000.3 Hz), every harmonic's fold |k f - n fs| with its order, excluded "
    "near-coincident lines, unexplained lines.\n"
    "- sweep_harmonics: per-order dBc from ESS harmonic IRs, order k read only for f <= 0.8 fs/(2k).\n"
    "dut: clips (output clip; input = the stimulus clip, needed for sweep_harmonics), stimulus, loopback (BlackHole "
    "16ch), plugin (offline render). Single-tone THD says nothing about envelope- or level-dependent distortion "
    "(not_covered). Real-material status per mode (the earshot-tanh AU gate, expected values from Fourier integrals): "
    + "; ".join(f"{m}: {measure.real_material(m)}" for m in measure.DISTORTION_MODES) + ". "
    + measure.CONVERTER_LABEL + ".")
measure_distortion = mcp.tool()(measure_distortion)


@mcp.tool()
def list_sources(kind: str | None = None) -> str:
    """Everything capturable: apps (pid, bundle_id, playing), devices, browser tabs. kind: apps|devices|tabs."""
    return _run(core.list_sources, kind)


@mcp.tool()
def check_permissions() -> str:
    """Is System Audio Recording (needed for app/system taps) granted? Records nothing.

    granted: true | false | null (null: not knowable here). tcc_preflight: TCC's own answer (granted | denied |
    not_determined | unavailable). tap_create: a private tap created and destroyed with no IO. Opens of tap sources
    already run the TCC check and fail with a clear error when it is denied.
    """
    return _run(core.permissions)


@mcp.tool()
def open_stream(source: str, ring_s: float = 30, mute: bool = False, mode: str | None = None,
                allow_system_mute: bool = False, client: str | None = None, idempotency_key: str | None = None) -> str:
    """Start buffering a source (ring_s seconds of history, 1..600). Returns stream_id and start info.

    source: system | system-except:<pid|app>[,<pid|app>...] | app:<bundle id|name> | pid:<n> | device:<uid|name> |
    tab:<browser id>:<tab id>. system-except: is everything the default output plays except those processes (pids
    and/or bundle ids / names, matched like pid: / app:), e.g. system-except:com.google.Chrome next to tab sources.
    Opening the same source again shares one stream. mute silences the source on the speakers only while earshot reads
    it (muted_when_tapped: it is heard again as soon as the stream closes or the daemon dies): app: covers the WHOLE
    bundle (all its processes, later ones too), pid: and tab sources mute narrowly; on "system" / "system-except:" it is
    refused unless allow_system_mute=true. Fails with a clear error when System Audio Recording is denied. Check source_alive: false (with warning) once a tapped process exited.
    mode (tabs only): hook (default) or tabcapture. Close it with close_stream when done.
    client names you in the activity log (default: your lease holder name). idempotency_key: the same client + key
    within 10 min returns the first result without reopening (idempotent_replay: true); the same key with other
    arguments is an error.
    """
    return _run(activity.call, "open_stream", core.open_stream, source, ring_s=ring_s, mute=mute, mode=mode,
                allow_system_mute=allow_system_mute, client=client, idempotency_key=idempotency_key)


@mcp.tool()
def close_stream(stream_id: int, client: str | None = None) -> str:
    """Release your lease on a stream; it stops when nobody holds one."""
    return _run(activity.call, "close_stream", core.close_stream, stream_id, client=client)


@mcp.tool()
def list_streams() -> str:
    """Open streams: source, rate, buffered seconds, gaps, quiet_frames (idle source, zero-filled), stalled flag, source_alive (+warning when the tapped process exited), lease holders, current level."""
    return _run(core.streams)


@mcp.tool()
def snapshot_stream(stream_id: int, last_s: float | None = None, from_unix: float | None = None,
                    to_unix: float | None = None, client: str | None = None) -> str:
    """Past audio from a stream -> clip_id (for analyze_clip). Give last_s, or from_unix and to_unix.

    Returns start_unix: clip time = your_unix_time - start_unix, gaps_in_window, capture_holes, time_reference,
    latency_ms, channels/downmixed_from/channels_dropped, requested_s, and
    warning_short when the clip is shorter than asked (ring too small, not enough audio yet).
    """
    return _run(activity.call, "snapshot_stream", core.snapshot, stream_id, last_s=last_s, from_unix=from_unix,
                to_unix=to_unix, client=client)


@mcp.tool()
def record_stream(stream_id: int, seconds: float, client: str | None = None) -> str:
    """Future audio: wait until `seconds` (<= the stream's ring_s) of new audio exists -> clip_id (warning_short if cut short)."""
    return _run(activity.call, "record_stream", core.record_stream, stream_id, seconds, client=client)


@mcp.tool()
def capture_many(sources: list[str], seconds: float = 5.0, mute: bool = False, mode: str | None = None,
                 allow_system_mute: bool = False, exclude_tab_browsers: bool = True, client: str | None = None,
                 idempotency_key: str | None = None) -> str:
    """Record several sources over the SAME wall window, one clip each (the multi-agent split primitive).

    Returns clips [{source, clip_id, start_unix, start_offset_ms, time_reference, latency_ms, sample_rate, capture_holes,
    gaps_in_window, warning_short?, ...}] in input order, window {from_unix, to_unix}, sample_rates / mixed_rates
    (nothing is resampled), latency_spread_ms (spread of the clips' estimated latencies), and alignment_uncertainty_ms:
    null with alignment_uncertainty_reason until a stream measures its own latency (each clip carries
    latency_error_ms / latency_error_reason). A source that fails gives {source, error} and does not stop the others
    (failed = how many). Quiet sources give silence. Opens and closes the streams itself.
    mute silences each source on the speakers: only for processes you started; app: sources mute the WHOLE bundle
    (e.g. all of Chrome), pid: and tab sources narrowly, and only while the stream is read (muted_when_tapped). It is
    never applied to "system" / "system-except:" (that entry gets a note) unless allow_system_mute=true.
    With "system" and tab: sources in one call, system becomes system-except:<the tabs' browser bundle ids> so tab audio
    is not counted twice; that clip says so (auto_excluded, auto_exclude_reason, requested_source) and is not the full
    mix. exclude_tab_browsers=false keeps the browser in system. open_stream never does this (it sees one source).
    mode (tabs only): hook | tabcapture.
    client / idempotency_key: as in open_stream (a replay returns the first clips and captures nothing new).
    """
    return _run(activity.call, "capture_many", core.capture_many, sources, seconds=seconds, mute=mute, mode=mode,
                allow_system_mute=allow_system_mute, exclude_tab_browsers=exclude_tab_browsers, client=client,
                idempotency_key=idempotency_key)


@mcp.tool()
def play_to_device(device: str, clip: str, allow_default: bool = False, client: str | None = None) -> str:
    """Play a clip_id or audio file path into an output device and return when playback ends.

    Use a virtual device (e.g. "BlackHole 16ch", inaudible) to inject a test signal, and capture it back with
    capture_many / open_stream on device:<same name>. The default/system output is refused unless allow_default=true
    (it would sound aloud).
    """
    return _run(activity.call, "play_to_device", core.play_to_device, device, clip, allow_default=allow_default,
                client=client)


@mcp.tool()
def wait_for_sound(stream_id: int, until: str = "sound", threshold_db: float = -50, hold_s: float = 0.2,
                   timeout_s: float = 30) -> str:
    """Block until the stream's rms level is above (until=sound) or below (until=silence) threshold_db for hold_s.

    Returns met, at_unix (when it began), waited_s, level, downmixed_from / channels_dropped (null = unknown). On a
    mixdown (downmixed_from set) the level is the mixdown's, not the source's (absolute_level_valid false), and
    threshold_db is applied to that mixdown level: on a 16-ch tap the default -50 dB acts as about -68 dBFS of the
    source. met=false means the timeout hit first.
    """
    return _run(core.wait_for, stream_id, until=until, threshold_db=threshold_db, hold_s=hold_s, timeout_s=timeout_s)


@mcp.tool()
def stream_levels(stream_id: int, window_s: float = 0.4) -> str:
    """Peak and rms dBFS of the last window_s seconds of a stream (null = silence). Carries downmixed_from and
    channels_dropped (null = unknown); when downmixed_from is set the levels are a mixdown's, absolute_level_valid is false."""
    return _run(core.levels, stream_id, window_s=window_s)


@mcp.tool()
def watch_events(after_seq: int = 0, epoch: str | None = None, limit: int = 200,
                 categories: list[str] | None = None) -> str:
    """What changed since your cursor: process (process_appeared/gone, output_started/stopped), device (device_added/
    removed, default_output_changed, rate_changed), stream (stream_opened/closed, source_alive_changed, stalled_changed,
    stream_rebuilt, rebuild_failed, capture_hole) and tab (browser_connected/disconnected, tab_appeared/gone,
    tab_source_joined) events, each {seq, unix, category, type, ...}, oldest first.

    First call: no epoch. Then pass back `epoch` and `next_after_seq`. resync_required: true (first call, the daemon
    restarted, or your events fell off the bounded log) comes with `snapshot` {apps, devices, tabs, browsers, streams}
    taken now (it already reflects events up to snapshot_seq). categories: any of process, device, stream, tab.
    Does not block: call again to poll.
    """
    return _run(core.events, after_seq=after_seq, epoch=epoch, limit=limit, categories=categories)


@mcp.tool()
def diagnose_stream(stream_id: int, window_s: float = 1.0, threshold_db: float = -60) -> str:
    """Why is this stream silent? Ordered checks; the first failing one is `cause`, with `detail` and `remedy`.

    Order: permission (taps: System Audio Recording) -> source (tapped process gone or not running output; device not
    alive or nothing playing into it; tab: browser disconnected, tab closed, not audible, no page source joined, every
    source at another rate) -> not_muted_elsewhere (a muted earshot tap of a process playing into this device) ->
    stream_running (stalled) -> signal (frames arrive but are exactly zero: the source outputs digital silence).
    silent: rms over window_s below threshold_db. cause is null when not silent; `checks` lists every check (ok null =
    not knowable). Sees only this daemon: a mute by another earshot daemon or another app is not visible.
    """
    return _run(core.diagnose, stream_id, window_s=window_s, threshold_db=threshold_db)


@mcp.tool()
def route_tab(tab: str, device_label: str | None = None, gain_pct: float | None = None, pan: float | None = None,
              remember: bool = False, forget: bool = False, list_saved: bool = False, client: str | None = None,
              idempotency_key: str | None = None) -> str:
    """Send one browser tab's audio to an output device by label (e.g. BlackHole 16ch); null resets it.
    gain_pct 0..400 (100 = unchanged) and pan -1 (left) .. +1 (right): set on the tab's Web Audio output (hook mode),
    ramped over 50 ms; they change BOTH what the listener hears and the tab's capture stream (its levels are then not
    the page's). Pan is the equal-power StereoPannerNode law (hard pan of centred audio sums both channels, +6 dB).
    At 100 / 0 the path is bit-exact. <audio>/<video> played directly are adjusted too once off neutral
    (media_adjusted); cross-origin media without CORS gets el.volume only, gain <= 100 %, never silenced
    (media_volume_only; its boost / pan counts in media_unadjusted); a reload or new frame starts at 100 / 0. A call with only gain_pct/pan (no
    device_label) keeps the device. remember=true (with device_label) saves the device for the tab's origin: new
    tabs and navigations of that origin are routed to it; forget=true clears it; list_saved=true returns every saved
    origin -> device (any tab of that browser). client / idempotency_key: as in open_stream."""
    return _run(activity.call, "route_tab", core.route_tab, tab, device_label=device_label, gain_pct=gain_pct, pan=pan,
                remember=remember, forget=forget, list_saved=list_saved, client=client, idempotency_key=idempotency_key)


@mcp.tool()
def mix_state() -> str:
    """SoundBoard's mixer (Debug build's dev socket; started with `open -b` if not running): each source with its
    SoundBoard key, name, pids, audible, volume_db / boost_db / mute, route and route_device, effects, and
    SoundBoard's own meters (a second opinion, not a measurement). Use the key or name with mix_set / mix_effect."""
    return _run(mixer.mix_state)


@mcp.tool()
def mix_set(source: str, volume_db: float | None = None, boost_db: float | None = None, mute: bool | None = None,
            route: str | None = None, follow_system: bool = False, verify: bool = True, client: str | None = None,
            idempotency_key: str | None = None) -> str:
    """Change one SoundBoard source, then listen to prove it. source: SoundBoard key, name or pid (see mix_state).

    volume_db <= 0 (linear volume = 10^(dB/20)); boost_db 0..12.04 (boost 1..4); mute; route = output device name or
    uid (follow_system=true goes back to the default). verify (closed loop): PRE = unmuted pid: tap of the app, POST =
    the loopback device the source is routed to (e.g. BlackHole 16ch), one capture_many window, latency-aligned
    least-squares gain vs the gain the settings imply. verify.outcome: verified | mismatch | unverifiable (permission,
    source silent or not steady, slot not audible, excluded, POST not a loopback) | changed_by_other_writer (state
    revision moved during the window). A route change also checks the source left the old device (if a loopback).
    client / idempotency_key: as in open_stream (a replay changes and measures nothing).
    """
    return _run(activity.call, "mix_set", mixer.mix_set, source, volume_db=volume_db, boost_db=boost_db, mute=mute,
                route=route, follow_system=follow_system, verify_change=verify, client=client,
                idempotency_key=idempotency_key)


@mcp.tool()
def mix_effect(source: str, action: str, kind: str | None = None, effect_id: str | None = None,
               parameter: str | None = None, value: float | None = None, bands: list[dict] | None = None,
               params: dict | None = None, bypass: bool | None = None, name: str | None = None,
               verify: bool = True, client: str | None = None) -> str:
    """Built-in SoundBoard effects on one source (Audio Units, removes and deletes are refused). action: add (kind:
    parametricEQ|eq10|eq31|balancePan|lift|overdrive|loudnessComp|monoSplit|headphoneEQ, optional bands
    [{frequency, gain, q, kind: peak|lowShelf|highShelf|lowPass|highPass|notch}] and params) -> effect_id; set
    (effect_id, parameter e.g. preamp | b0.gain | band3, value); bypass (effect_id, bypass). verify as in mix_set:
    the expected gain is modelled for parametric EQ on a steady tone (SoundBoard's RBJ design at the tone); other
    effects come back measured with outcome unverifiable."""
    return _run(activity.call, "mix_effect", mixer.mix_effect, source, action, kind=kind, effect_id=effect_id,
                parameter=parameter, value=value, bands=bands, params=params, bypass=bypass, name=name,
                verify_change=verify, client=client)


@mcp.tool(name="activity")
def activity_log(client: str | None = None, tool: str | None = None, limit: int = 50) -> str:
    """Recent entries of the per-client activity log (one line per capture / stream / mix / route call): time, client,
    tool, args summary, outcome ok|error, duration_ms, idempotent_replay. Filter by client and / or tool; the last
    `limit` entries, oldest first."""
    return _run(activity.read, client, tool, limit)


def main() -> None:
    mcp.run("stdio")


if __name__ == "__main__":
    main()
