# CRISP focus investigation: five YX trials

**14 December 2026 · Evomachine refactor branch · Microscope lab report**

All times are Europe/London (UTC on this date). This report covers the five YX trials discussed today, the complete remainder of try5, the calibration-delay experiment, and the Python-environment investigation. It distinguishes logged events, code-path explanations and hypotheses. Earlier scratch notes record intermediate findings; this report supersedes their provisional conclusions.

> **Main finding:** try5 completed five full passes over 22 FoVs: **220 saved images**, with **110/110 recorded focus outcomes reporting In Focus**. It stopped following a user stop request, not a logged focus failure. The strongest demonstrated software issue is that managed **Go to FoV can replace an already working calibration**, whereas strategy startup has a separate mechanism that preserves an existing lock. Increasing the Set Gain delay from 1 to 10 seconds is active in tries 4 and 5, but its independent causal benefit has not yet been isolated.

[TOC]

## 1. What was tested and what evidence is available

The original observation was that the image looked good when manually focused and in live view, but could become defocused during experiment preparation. The operator clarified the usual sequence as **Calibrate → Lock → Initialise FoVs → Start Strategy**. The logs additionally reveal a managed Go to FoV operation in try2.

Evidence consists of the normal rotated application/serial logs, saved TIFF images and embedded `FrameMetaData`, the current source code and Git diff, and the operator's observations. Raw images and logs were not modified. No hardware commands were sent during analysis. Other later sessions are outside the scope of this report.

### Trial inventory

| Trial | Imaged FoVs | Saved images | Saved passes | Exposure timestamps | Set Gain delay | Observed outcome |
|---|---:|---:|---|---|---|---|
| Try1 | 12 of 22 registered | 24 | One incomplete pass | 15:14:53–15:16:41 | 1 s | Severe defocus in inspected first images; wrong Z already present before recalibration |
| Try2 | 22 | 88 | Two complete passes | 15:34:36–15:36:54 | 1 s | Operator reported a focus problem; managed move replaced the calibration, but sampled saved images show trap structure |
| Try3 | 1 | 4 | Two complete passes | 15:57:13–15:57:16 | 1 s | Clear saved images; manual lock preserved |
| Try4 | 2 | 8 | Two complete passes | 17:08:20–17:08:26 | 10 s | Clear saved images; lock preserved across nearby FoVs and return visits |
| Try5 | 22 | 220 | Five complete passes | 17:16:21–17:37:29 | 10 s | Repeated tracking across the chip; all recorded focus outcomes F; user stop at 17:38:35 |

Each FoV acquisition saves one image with 450 nm excitation / 527 nm filter and one with 565 nm excitation / 592 nm filter. Saved frames examined here record 200 ms exposure and 29% illumination. The full frame is 3200 × 3200 pixels. In the analysis, “pass” means `callback_id + 1`; pass 1 is the strategy's initial acquisition. The strategy queues a second pass immediately after initialization before entering its recurring wait, so these are not uniformly spaced timepoints.

### Image comparison

![Figure 1. First FoV in each trial, both imaging channels.](figures/01_trial_images.png)

**Figure 1.** First saved FoV0 image in each channel and trial. Try1 has broad illumination without clear trap structure; subsequent trials show recognizable traps. Each panel uses its own linear 1st–99.7th-percentile contrast limits. These displays assess visible structure, not intensity differences or quantitative optical resolution. No live-view “before” images were supplied, so the exact loss relative to the operator's best manual focus cannot be measured. Stage coordinates were zeroed between sessions and are not directly comparable as absolute physical heights.

## 2. Three concepts that must be kept separate

**Calibration** determines CRISP sensor response, gain and focal reference. **Lock** engages feedback around that reference. **Image focus** describes sharpness of the biological/device structures in the camera image. CRISP senses a reflected interface, not camera-image sharpness, so a stable lock can maintain the wrong imaging plane. ASI describes this reflective-interface operation in its [CRISP manual](https://www.asiimaging.com/downloads/manuals/CRISP%20Autofocus%20Manual.pdf).

| State / action | Meaning in this system | What it does not establish |
|---|---|---|
| `R` — Ready | CRISP is available, feedback not locked | That Lock will preserve the desired camera plane |
| `K` — correcting | Feedback engaged, error outside tolerance; `is_locked()` returns true | A lost/disengaged lock; a need to recalibrate |
| `F` — In Focus | Feedback engaged, sensor error within tolerance | That camera structures are at their optimal focal plane |
| `I` — Idle | CRISP idle, no active focus lock | Why it entered Idle |
| `D`, `N`, `E` | Dim signal, inhibited feedback, or error respectively | A unique failure cause without more diagnostics |
| Set Gain (`2LK F=67`) | Gain-calibration stage | Completion merely because the command was acknowledged |
| Reset Offset (`2LK F=111`) | Establishes zero error at the current plane | A software image-focus search |
| Unlock (`2UL`) | Disengages feedback; does not itself run a calibration | That Z has returned from an earlier calibration movement |

The CRISP return codes use a card address of **2** in these logs. A successful `:A` command acknowledgement is not a measured completion signal.

### Two different waits

The calibration sequence is: apply settings → Idle → Set Offset → Log Cal → Dither → Set Gain → **wait** → Unlock → **short wait** → optionally Lock. Today we changed only the wait between Set Gain and Unlock. The later short wait is after a different hardware command and is not a repeated calibration.

After Lock or an XY move, navigation separately polls `K` for up to **60 seconds**, normally every **2 seconds**. Increasing the Set Gain pause does not change this settling policy. In the current implementation a `K` timeout warns and can still allow acquisition because `K` counts as locked; this is a remaining weakness, but **no such timeout occurred in any of these five trials**.

The operator observed that Z may travel toward one end of its range and back before converging. Interrupting Set Gain near an extreme is therefore a plausible timing failure. It is not yet proven: the logs do not record intermediate Z/state throughout Set Gain. The observed endpoints cannot yet be identified as physical stage limits rather than configured/calibration excursion bounds. The logged CRISP lock range is 0.1 mm (100 µm).

## 3. Why the software recalibrated in tries 1 and 2

The relevant distinction is **the workflow entered and the navigator's cached configuration**, not the number of FoVs.

### Configuration reconciliation can replace a working lock

In [`navigation.py`, `_ensure_autofocus_config()`](../../../evomachine/navigation.py), navigation compares the requested CRISP configuration with `_active_autofocus_initialise_config`. This cache describes what navigation remembers applying; it is not a readback of the controller's actual calibration.

1. `initialise_fovs()` clears the cache to `None`.
2. GUI manual calibration invalidates navigation's cached state. Successful completion does not update the navigator with the applied configuration; pressing GUI Lock does not adopt it either.
3. On managed arrival, a requested non-`None` configuration differs from the empty cache. `_ensure_autofocus_config()` therefore unlocks an active controller and calls `_initialise_and_lock_autofocus()`.
4. Despite its name, `Autofocus.initialise_autofocus()` is an alias for **full `run_calibration()`**, including Set Offset and Set Gain. `_handle_arrival()` subsequently locks it when configured to do so.

The serial sequence in try2, with F before an explicit Unlock and full calibration, fits this configuration-reconciliation path. The old payload/cache values are not logged directly; this explanation is reconstructed from the code and the exclusive sequence of observed actions. There is no intervening software-focus search in that sequence.

### Strategy startup has a separate preservation path

`prepare_run()` checks whether the hardware is already locked. If so, it sets `reuse_startup_lock` and `retain_startup_settings`. The first strategy move skips first-arrival setup/saved Z; subsequent ordinary arrivals retain the startup settings unless an explicit FoV configuration or deliberate refocus overrides them. When there is no configured global calibration object, startup falls back to `autofocus.tiger_config`.

This safeguard was already present before today's changes. It is not a fix implemented today. A warning saying “preserving the existing CRISP lock and settings” reports that preservation policy, not a focus failure.

![Figure 2. Navigation paths and calibration decisions.](figures/06_navigation_paths.png)

**Figure 2.** Managed Go to FoV outside a strategy lacks the startup-preservation path. Try1 also lacked a startup lock to adopt. The green path explains tries 3–5.

### Two similarly named movement controls have different effects

| Logged command | Code path | Focus behavior |
|---|---|---|
| `stage.move_fov` | Relative movement through the stage controls | Moves approximately one camera FoV; does not invoke navigator calibration reconciliation |
| `fov.move` — Go to FoV | Registered FoV move with `manage_focus=True` | Applies arrival/departure policies, configuration reconciliation and, if needed, software focus/recovery |
| Strategy `MOVE` | Navigator with active strategy context | Can preserve an established startup lock and retain its settings |
| `fov.initialise` | Registers FoVs and resets navigation bookkeeping | Does not itself issue a CRISP calibration sequence in these logs |

## 4. Detailed trial reconstructions

### Try1 — an already displaced system was recalibrated

- **15:06:34:** manual GUI calibration begins after coordinate zeroing. SNR 6.5 and dither 1885 pass the configured thresholds.
- **15:06:51–52:** Set Gain is followed by Unlock after one second. Ready-state error is 212; the operator presses Lock at 15:06:57.
- The subsequent manual scan shows plausible tracking: Z near 0.4 µm at its start and about +20.2 µm near Y = −10906 µm at 15:09:42–46.
- **15:12:51:** Initialise FoVs registers 22 positions. **15:14:02:** Configure changes the independent manual software-focus settings; the handler does not itself move Z or disable CRISP.
- **15:14:20:** strategy startup queries CRISP and receives **I**. There is no active lock for startup to preserve.
- The first move commands **XY only** to FoV0. At 15:14:22 the measured Z is already **−100.52 µm**.
- Navigation's first-arrival configuration reconciliation runs another full calibration at that position. It measures SNR 5.9 / dither 1290, then locks at 15:14:45.
- The first saved image records **Z = −95.13 µm**. Twenty-four images across FoVs 0–11 are saved before the operator stops the strategy at 15:17:01.

**Explanation:** the trigger for the second calibration is understood: startup found Idle, then navigation applied the requested/default configuration against an empty cache. The severe focus displacement predates that calibration. The log does not explain how CRISP became Idle or how the large Z change occurred between the manual scan and strategy move. Possible interrupted calibration, controller/manual actions or optical lock failure remain hypotheses. It would be incorrect to claim that Initialise FoVs or the first Lock directly caused the −100 µm movement on this evidence.

All 13 recorded strategy focus outcomes were F, including an arrival beyond the last saved FoV. This is a concrete example of **sensor “In Focus” not guaranteeing a sharp camera image**.

### Try2 — an active lock was deliberately replaced by Go to FoV

- **15:30:36:** GUI calibration begins. SNR 6.6 / dither 926 pass. Set Gain at 15:30:53 is followed by Unlock at 15:30:54.
- At **15:30:55**, Ready-state error is **2253** despite calibration being declared successful. Calibration acceptance tests use SNR and dither magnitude, not final Ready error, restored Z or camera sharpness.
- **15:31:29:** operator locks; error initially reads 2162, then 170 at 15:31:35. A manual scan subsequently tracks to about +20 µm.
- **15:32:50:** Initialise FoVs clears navigation bookkeeping. **15:33:49:** managed Go to FoV (`fov.move`) runs.
- At arrival, CRISP reports F. At **15:33:51**, software explicitly sends Unlock and runs a second full calibration. This sequence contains no software image-focus search. The second SNR/dither are 6.5 / 706; Set Gain at 15:34:09 is followed by Unlock one second later.
- It relocks at **15:34:14**. Z is briefly −1.76 µm, then near −0.3 µm at 15:34:16.
- **15:34:36:** strategy startup preserves the resulting lock. All 44 recorded strategy focus outcomes are F. Eighty-eight images represent two complete passes over 22 FoVs; the operator stops at 15:37:18.

**Explanation:** Go to FoV replaces the working lock through configuration bookkeeping, not demonstrated spontaneous lock loss. The high error after the first calibration is a separate reason to suspect timing/reference handling. However, the first saved images show clear trap structure; the available evidence does not justify calling all of try2 an imaging failure. Without saved best-focus reference images, the magnitude of the operator-reported focus degradation is unknown.

### Try3 — one stationary FoV works with the original one-second pause

- GUI calibration runs at **15:53:37–57**, using the same one-second Set Gain pause. SNR 6.6, dither −1629, Ready error −208.
- The operator locks at **15:56:34** and receives F. The approximately 2 minute 39 second gap after calibration could contain physical adjustments that application logs cannot establish.
- Initialise FoVs at **15:57:09**, then startup at **15:57:13**, preserves that lock. There is no second calibration, offset reset or Unlock before imaging.
- All four images show clear trap structure. Recorded exposure Z values are −0.08, +0.01, −0.03 and −0.02 µm: **0.09 µm total span**. Stop is requested at 16:00:36.

**Explanation:** a usable reference and existing lock survive startup with almost no XY travel. This proves the old sequence can work, not that it always works. The four images span only 2.3 seconds and do not test long-term stability. After the operator described slower convergence, the timing hypothesis was retained rather than rejected based on this one success.

### Try4 — two nearby FoVs work with the ten-second pause

- Calibration begins **17:06:24**. Set Gain at **17:06:41** is followed by Unlock at **17:06:51**, verifying the new ten-second delay. SNR 6.5, dither 1368, Ready error −161.
- Lock at **17:06:58** reports F. One transient K during later pre-run refreshes returns to F; this is correction, not disengagement.
- A direct `stage.move_fov` at **17:07:17** moves approximately 520 µm in Y without a managed calibration workflow. Initialise FoVs follows at 17:07:26.
- Startup at **17:08:19** preserves the lock. Acquisition visits **0 → 1 → 0 → 1**, using XY-only moves; every strategy focus outcome is F.
- Eight clear images are saved over 5.9 seconds, Z spanning **−0.31 to −0.07 µm**. No second calibration or Unlock occurs before imaging. Stop is requested at 17:10:29.

**Explanation:** the ten-second pause is active, and a working lock survives both startup and movement. It supports the delay experiment but does not isolate its benefit, because try3 succeeded with one second and neither run entered try2's managed recalibration path.

### Try5 — full-chip repeated imaging remains successful until the user stop

- **17:12:28:** one manual calibration. SNR **6.5**, dither **892**. Set Gain at **17:12:45**, Unlock at **17:12:55**, Ready error **−10** at 17:12:57.
- **17:12:59:** operator locks. Direct stage FoV movements map the chip. Initialise FoVs at **17:16:10** is followed by startup at **17:16:16**, which explicitly preserves the established lock.
- The strategy records **110/110 focus outcomes as F**, with no second calibration, recovery sequence or focus timeout before the stop request. There are no application ERROR records before that request in the inspected session logs.
- **220 TIFFs** contain five complete passes over FoVs 0–21, two channels each. The saved exposure period is **21 min 8 s**, from 17:16:21.682 to 17:37:29.900. This is repeated navigation-event monitoring, not continuous focus telemetry.

| Pass | First–last image time | Images | FoV0 mean exposure Z | FoV21 mean exposure Z |
|---|---|---:|---:|---:|
| 1 | 17:16:21–17:17:31 | 44 | −0.330 µm | +19.180 µm |
| 2 | 17:17:37–17:18:49 | 44 | −0.270 µm | +19.195 µm |
| 3 | 17:23:52–17:25:04 | 44 | −0.485 µm | +19.065 µm |
| 4 | 17:30:07–17:31:14 | 44 | −0.375 µm | +19.210 µm |
| 5 | 17:36:18–17:37:29 | 44 | −0.510 µm | +19.095 µm |

Mean Z here averages the two channel metadata readings, which occur sequentially. Across the five passes, the largest per-FoV range of these means is **0.240 µm**. This describes coordinate repeatability; it is not a measurement of optical focus error or a guarantee of submicrometre biological-plane stability.

![Figure 3. Try5 Z tracking and observed states across all five passes.](figures/02_try5_tracking.png)

**Figure 3.** The roughly 19.5 µm change in tracked height over approximately 10.92 mm of Y travel is consistent with chip tilt/topography being followed, not a progressive runaway. The repeat passes overlap closely. The residual panel subtracts each FoV's first-pass mean; zeros are reference subtraction, not perfect-focus measurements. State samples show normal K corrections interspersed with F outcomes.

Of 110 arrivals, **37 required no K polling**, **67 reached F at the next poll (~2.0 s)** and **6 at the following poll (~4.1 s)**. Thus **73/110 arrivals benefited from an explicit settling wait**. The maximum observed first-K-to-F interval is 4.074 s. Actual convergence can occur between polls, so these are observation intervals, not precise controller response times.

![Figure 4. Observed settling waits in try5.](figures/03_try5_settling.png)

**Figure 4.** Every sampled arrival eventually returns F. A K sample is not a failed trial or a trigger to recalibrate by itself.

![Figure 5. Final complete pass, all 22 FoVs, 450 nm excitation.](figures/04_try5_final_pass.png)

**Figure 5.** Whole-frame overview of all 22 FoVs in the final pass. Trap structure remains recognizable throughout the displayed set. Some fields contain extra bright features; these are scene content and are not independently classified here. Contact sheets cannot establish optimal focus of individual cells. The 565 nm images were inventoried by metadata; visual coverage is the two-channel FoV0 comparison plus these 450 nm overviews and selected first/final pairs, not a quantitative audit of every image.

![Figure 6. Representative first and final images in try5.](figures/05_try5_first_last.png)

**Figure 6.** FoVs 0, 5, 10, 15 and 21 in passes 1 and 5. Similar visible structure supports repeatability, without claiming a calibrated sharpness metric.

#### What happened when try5 stopped

The last image is at **17:37:29.900**, about **65 seconds before** the user stop request at **17:38:35**. All five passes are complete; no half-completed saved pass appears in the metadata inventory.

Micro-Manager health-check errors appear at **17:38:36**, followed by failed attempts to stop camera live mode/acquisition and `Empty`/shutdown exceptions around **17:38:38**. Cleanup explicitly unlocks CRISP at **17:38:38**; another cleanup/shutdown attempt unlocks it again at 17:38:48. These unlocks are **after acquisition and after Stop**, not evidence of a mid-run focus failure. A shutdown request follows at 17:38:45.

The user reports an accidental stop. The log confirms a user stop command; it does not establish the underlying cause of the camera connection errors, nor whether a latent camera problem existed before the command. Similar Micro-Manager shutdown timeouts occur after earlier trials. Stop/shutdown robustness is a separate unresolved issue and was not changed today.

## 5. Calibration measurements across the day

| Trial / calibration | Start | Trigger | SNR | Dither reading | Set Gain → Unlock | Ready error before Lock |
|---|---|---|---:|---:|---:|---:|
| 1 / 1 | 15:06:34 | Manual Calibrate | 6.5 | 1885 | 1 s | 212 |
| 1 / 2 | 15:14:22 | First strategy arrival, no startup lock | 5.9 | 1290 | 1 s | Not sampled |
| 2 / 1 | 15:30:36 | Manual Calibrate | 6.6 | 926 | 1 s | 2253 |
| 2 / 2 | 15:33:51 | Managed Go to FoV | 6.5 | 706 | 1 s | Not sampled |
| 3 / 1 | 15:53:37 | Manual Calibrate | 6.6 | −1629 | 1 s | −208 |
| 4 / 1 | 17:06:24 | Manual Calibrate | 6.5 | 1368 | 10 s | −161 |
| 5 / 1 | 17:12:28 | Manual Calibrate | 6.5 | 892 | 10 s | −10 |

Configured acceptance thresholds are SNR ≥2 and absolute dither reading ≥100. All calibrations pass those checks. Dither sign is preserved in this table; a negative reading is accepted by magnitude and is not itself a failure. ASI expects error near zero after Set Gain and describes Reset Offset at the desired plane; these are distinct from a large useful dither measurement. [ASI CRISP Control guidance](https://docs.asiimaging.com/crisp_mm_plugin).

All logged calibrations apply NA 0.9, IR LED 70%, loop gain 10, averaging 5, update rate 10 ms and lock range 0.1 mm. Those values were not changed for the delay trial. Actual objective NA should still be confirmed against the physical objective. Increasing IR intensity is not the first diagnostic suggested by these passing SNR measurements.

## 6. Every code change made during this investigation

The final runtime change is confined to [`evomachine/bindings/asitiger/autofocus.py`](../../../evomachine/bindings/asitiger/autofocus.py). The exact current diff is saved as [`data/autofocus_changes.patch`](data/autofocus_changes.patch).

| Change | Contributor / sequence | Purpose and effect |
|---|---|---|
| Replaced `self.pause_short` after Set Gain with a literal `10.0` | Assistant, initial quick test | Allow 10 seconds before sending Unlock; leave all other pauses unchanged |
| Added constructor parameter `pause_test: float = 10` and changed the wait to `self.pause_test` | Operator's subsequent edit | Give the experimental gain pause its own setting |
| Added validated assignment `self.pause_test = self._validate_pause(...)` | Assistant, at operator request | Store the parameter on the object; without it the wait would raise AttributeError after Set Gain |
| Added comment identifying the gain-settling hardware timing trial | Assistant | Explain why this pause differs from `pause_short` |

Final relevant code:

```python
# Constructor parameter:
pause_test: float = 10

# Constructor assignment:
self.pause_test: float = self._validate_pause(
    pause=pause_test, name="pause_test"
)

# Within calibration:
self.tiger.crisp_get_set_state(
    card_address=self.card_address, value=CRISPSetState.SET_GAIN
)
if self._wait_for_calibration_pause(self.pause_test, stop_event):
    self._calibration_cancelled(stop_event)
    return self._cancelled_result(measurements)
if self._calibration_cancelled(stop_event):
    return self._cancelled_result(measurements)
self._unlock()
if self._wait_for_calibration_pause(self.pause_short, stop_event):
    self._calibration_cancelled(stop_event)
    return self._cancelled_result(measurements)
```

The wait remains interruptible when a stop event is supplied. The extra cancellation check catches Stop arriving just after the wait returns, before Unlock. The second wait follows Unlock and serves a different settling boundary. Neither wait reruns calibration. This is still a **fixed pause**, not a poll-until-complete implementation.

Tests: `tests/test_autofocus.py` passed **15/15** after the initial delay change and again after adding the validated assignment; `git diff --check` passed. Those tests use fake hardware/injected sleep and do not establish that ten seconds is sufficient on the physical controller. Tries 4 and 5 provide the actual hardware evidence that the longer pause was used successfully.

**No navigation behavior was changed today.** Lock preservation, K polling, managed Go to FoV behavior, Reset Offset API, and recovery policies already existed. No fix for the Go to FoV configuration-cache mismatch or camera cleanup failure was implemented. The untracked `strategy_YX.py` and other pre-existing notebooks/test backup files were not created or edited by this investigation. The current `uv.lock` also differs from Git, switching sibling packages to editable local sources; no assistant action here edited or synced that file, and its origin is not established by the logs. Do not attribute it to the CRISP delay patch.

Documentation/artifacts created during the investigation are the evolving [`scratch/crisp_yx_2026-12-14.md`](../../../scratch/crisp_yx_2026-12-14.md) and this report bundle, including its analysis script, figures, extracted CSVs and provenance manifest.

## 7. Python environment issue after restarting the GUI

Two different virtual environments exist:

| Launch context | Interpreter verified during diagnosis | Dependencies |
|---|---|---|
| Parent `evomachine_refactor` directory, no activation | uv-selected Python 3.14 | No matplotlib |
| Parent directory after `source venv/bin/activate` | `evomachine_refactor/venv/bin/python`, Python 3.11 | No matplotlib or PyQt5 |
| Actual project `evomachine` directory | `evomachine/.venv/bin/python`, Python 3.11 | GUI imports work |

The script's absolute path did not change the shell working directory or make the parent-level `uv run` select the project beside the script. Restarting exposed an interpreter-selection problem; the CRISP edits did not remove dependencies. The earlier GUI launch method is not established. Read-only/offline interpreter checks reproduced both missing-package cases, and importing `hardware_main` with the project interpreter succeeded and exposed a `pause_test` default of 10. No packages were installed or environment settings changed by the assistant.

Verified launch command:

```bash
cd /home/hslab/workspace_python/evomachine_refactor/evomachine
.venv/bin/python scripts/launch_hardware_gui.py
```

## 8. Findings, uncertainty and next work

| Finding | Confidence / limit | Follow-up |
|---|---|---|
| Try1 starts Idle and is displaced before its second calibration | Direct serial/coordinate evidence; origin of displacement unknown | Log continuous Z/state and physical/controller actions during preparation |
| Try2 Go to FoV replaces an F lock | Direct commands; configuration-cache explanation reconstructed from code | Adopt/track verified manual calibration consistently and add explicit reason logging |
| Tries 3–5 preserve startup locks | Explicit preservation logs and absence of acquisition-time recalibration | Preserve this behavior when fixing managed Go to FoV |
| Ten-second pause is active and successful in tries 4/5 | Direct command timestamps; no controlled causal comparison | Compare 1 s versus 10 s at the same starting defocus with complete calibration telemetry |
| Most try5 arrivals need more than one polling interval's immediate snapshot | 73 K waits, all resolve in observed ~2–4.1 s | Retain post-move settling checks; do not classify K alone as lock loss |
| F can coexist with a blurred image | Try1 gives both F outcomes and severe image defocus | Add an image-plane reference/quality check rather than equating F with sharpness |
| Try5 ends after Stop; camera cleanup errors follow | Direct event ordering, not proof of camera failure cause | Investigate Micro-Manager health/stop cleanup separately |

Recommended implementation work, **not performed today**:

1. Record the applied manual calibration in shared navigation state, and reconcile configuration values before deciding to recalibrate. Preserve explicit overrides and genuine recovery actions.
2. Replace the experimental gain pause with bounded completion/settling checks after confirming the controller firmware's transitions. Check calibration Ready/settled Z separately from post-Lock F convergence. Avoid interrupting an unfinished calibration or declaring it successful on timeout.
3. Log state, live error, lock offset (`LK Z?`), calibration gain, measured Z, command time and reason for each calibration. Error/offset are not themselves Z distances.
4. Make acquisition behavior on a persistent K timeout explicit: skip/stop/recover according to policy rather than silently accepting “locked” as “focused.” No timeout occurred today, so this is a code finding, not an explanation of a specific failed frame here.
5. If the operator sees a focus-plane shift while unlocked/Ready, test restoring the desired image plane, Reset Offset, then Lock, with before/after images. Reset Offset was discussed but was not added to the GUI or demonstrated as a fix today.

The earlier pre-refactor backup acquisition code uses a similar calibration sequence, so the timing concern alone does not prove a newly introduced refactor regression. Previous CRISP investigations, firmware information, objective identity and a known-good command sequence would help resolve remaining questions.

## 9. Reproducibility and source index

Run the analysis without launching the application:

```bash
cd /home/hslab/workspace_python/evomachine_refactor/evomachine
.venv/bin/python docs/reports/2026-12-14-crisp/build_report.py
```

The script imports plotting/TIFF/Markdown libraries only; it does not import the hardware application. It parses rotated files in chronological rotation order, reads all 344 TIFF metadata records, and renders selected image pixels. It writes CSVs, PNG/SVG figures and an HTML rendering with the figure PNGs embedded so the HTML can be shared by itself. Relative links to repository files/CSVs require the rest of the bundle or original checkout. The HTML can be printed to PDF from a browser; no separate PDF is required to view the figures.

| Trial | Image folder under `images/YX/` | Normal log basename under `logs/` (all rotations included) |
|---|---|---|
| 1 | `2026-12-14_Scott_spongeRNA_exp1` | `evom_2026-12-14_15-04-06-078775+0000.log*` |
| 2 | `try2` | `evom_2026-12-14_15-27-32-404085+0000.log*` |
| 3 | `try3` | `evom_2026-12-14_15-52-04-296710+0000.log*` |
| 4 | `try4` | `evom_2026-12-14_17-03-12-185416+0000.log*` |
| 5 | `try5` | `evom_2026-12-14_17-11-03-362301+0000.log*` |

Some archived `images/YX/Logs/try1` files omit the beginning of the 15:04 session; the complete normal rotations and the copies under `Logs/try2` resolve that gap. Early 14:20 setup/calibration logs were inspected during initial triage, but are not assigned to additional saved trials or counted in the seven calibrations above.

| Artifact | Contents |
|---|---|
| [frames.csv](data/frames.csv) | Trial, filename, pass, FoV, channel, timestamps, measured XYZ and acquisition settings for every TIFF |
| [navigation.csv](data/navigation.csv) | Navigation position/state events, with source log filenames and line numbers |
| [calibrations.csv](data/calibrations.csv) | Seven calibration sequences and measured gain-to-Unlock intervals |
| [try5_settling.csv](data/try5_settling.csv) | All 110 arrival/outcome pairs and observed K-to-F waits |
| [summary.json](data/summary.json) | Counts, timing and aggregate results |
| [figure_image_sources.csv](data/figure_image_sources.csv) | Exact image source and display contrast bounds for each rendered image panel |
| [log_manifest.json](data/log_manifest.json) | Parsed log filenames, byte counts and SHA-256 hashes |
| [autofocus_changes.patch](data/autofocus_changes.patch) | Runtime code diff from Git HEAD at report generation |

Manufacturer references checked on 14 December 2026: [ASI CRISP Control](https://docs.asiimaging.com/crisp_mm_plugin) for calibration/error guidance; [CRISP instruction manual](https://www.asiimaging.com/downloads/manuals/CRISP%20Autofocus%20Manual.pdf), especially printed pages 15 and 18–19, for state meanings, calibration behavior and lock-reference warnings. Manufacturer guidance supports interpretation; it does not establish the unrecorded cause of try1's displacement.
