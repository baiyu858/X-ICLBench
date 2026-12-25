import argparse,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
ASSET_VARIANTS=["closed_lid_antislip"]
def options():
    argv=["--gpu","0","--output","/tmp/unused","--expert","--grasp-roll-pitch","0","-67","--edge-station","0.067","--asset-variant","closed_lid_antislip","--contact-edge","front","--edge-calibrated","--search-grasp-yaw","--faster-motion","--close-wrist-policy","reverse","--press-after-reverse","--staged-release"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--session", type=int, default=0, choices=range(75))
    parser.add_argument("--hard", action="store_true")
    parser.add_argument("--hard-clutter-retry", type=int, default=0)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--motion", action="store_true")
    modes.add_argument("--expert", action="store_true")
    modes.add_argument("--replay-source", type=Path)
    parser.add_argument("--replay-diagnostic", action="store_true")
    parser.add_argument("--planned-capture", action="store_true")
    parser.add_argument("--skip-warmup-step", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--faster-motion", action="store_true")
    parser.add_argument("--asset-variant", choices=ASSET_VARIANTS, default="closed_lid")
    parser.add_argument("--contact-edge", choices=("front", "left", "right"), default="front")
    parser.add_argument("--edge-calibrated", action="store_true")
    parser.add_argument("--screen-open-route", action="store_true")
    parser.add_argument("--lookahead-open-wrist", action="store_true")
    parser.add_argument("--edge-station", type=float)
    parser.add_argument("--grasp-roll-pitch", type=float, nargs=2, metavar=("ROLL", "PITCH"))
    parser.add_argument("--open-step-deg", type=float, choices=(4., 6.), default=6.)
    parser.add_argument("--lip-lift-mm", type=float, choices=(0., 5., 8.), default=0.)
    parser.add_argument("--grasp-backoff-mm", type=float, choices=(8., 10., 12., 14., 16.), default=12.)
    parser.add_argument("--search-grasp-yaw", action="store_true")
    parser.add_argument("--front-wrist-range", type=float, choices=(65., 80., 90.), default=65.)
    parser.add_argument("--layout-offset", type=float, nargs=2, metavar=("DX", "DY"), default=(0., 0.))
    parser.add_argument("--layout-yaw-deg", type=float, default=0.)
    parser.add_argument("--adaptive-wrist", action="store_true")
    parser.add_argument("--regrasp-at", type=float)
    parser.add_argument("--open-angle", type=float, choices=(92.5, 94., 96., 100.), default=96.)
    parser.add_argument("--press-close-at", type=float, choices=(55., 65., 75., 85.))
    parser.add_argument("--press-from-peak", action="store_true")
    parser.add_argument("--press-other-arm", action="store_true")
    parser.add_argument("--oblique-press", action="store_true")
    parser.add_argument("--side-entry-press", action="store_true")
    parser.add_argument("--press-top-edge", action="store_true")
    parser.add_argument("--press-centering", action="store_true")
    parser.add_argument("--overhead-seating", action="store_true")
    parser.add_argument("--finish-open-with-press", action="store_true")
    parser.add_argument("--press-on-close-stall", action="store_true")
    parser.add_argument("--press-after-reverse", action="store_true")
    parser.add_argument("--regrasp-after-reverse", action="store_true")
    parser.add_argument("--close-centering-mm", type=float, default=0.)
    parser.add_argument("--open-centering-mm", type=float, choices=(0., 4., 8.), default=0.)
    parser.add_argument("--open-vertical-feedback", action="store_true")
    parser.add_argument("--brace-at-deg", type=float, choices=(18., 25., 40., 55.))
    parser.add_argument("--close-step-deg", type=float, choices=(3., 4., 6.), default=6.)
    parser.add_argument("--staged-release", action="store_true")
    parser.add_argument("--release-gap-mm", type=float, choices=(10., 14., 18.), default=14.)
    parser.add_argument("--seating-retry", action="store_true")
    parser.add_argument("--seat-after-release", action="store_true")
    parser.add_argument("--closing-grip-mm", type=float, choices=(.5, 2., 3.5), default=.5)
    parser.add_argument("--opening-grip-mm", type=float, choices=(.5, 2., 3.5), default=.5)
    parser.add_argument("--close-wrist-policy", choices=("nearest", "current", "reverse", "reverse_regrasp", "feedback"), default="nearest")
    parser.add_argument("--regrasp-edge", choices=("front", "left", "right"), default="front")
    parser.add_argument("--alternate-close-regrasp", action="store_true")
    parser.add_argument("--reset-before-close-grasp", action="store_true")
    parser.add_argument("--other-arm-close-grasp", action="store_true")
    parser.add_argument("--recover-open-grasp", action="store_true")
    parser.add_argument("--retain-opening-grip", action="store_true")
    parser.add_argument("--screen-regrasp-closure", action="store_true")
    parser.add_argument("--regrip-at-peak-mm", type=float, choices=(-6., 4., 8.))
    parser.add_argument("--align-peak-grip", action="store_true")
    parser.add_argument("--arm", type=int, choices=(0, 1))
    args = parser.parse_args(argv)
    translation_limit = .088 if args.hard else {28: .105, 35: .085, 40: .085}.get(args.session, .060)
    if (not all(math.isfinite(value) for value in args.layout_offset)
            or sum(value ** 2 for value in args.layout_offset) > (translation_limit + 1e-7) ** 2):
        parser.error(f"layout translation for this session must be at most {translation_limit * 100:g} cm")
    if not -12. <= args.layout_yaw_deg <= 12.:
        parser.error("layout yaw adjustment must be within 12°")
    if not 0. <= args.close_centering_mm <= 8.:
        parser.error("closing correction must be within 0–8 mm")
    if args.regrasp_at is not None and (not args.expert or not 20. <= args.regrasp_at <= 80.):
        parser.error("regrasp requires the expert and an angle between 20 and 80 degrees")
    if args.finish_open_with_press and not (args.expert and args.press_from_peak):
        parser.error("finishing by pressing requires the expert and closing by pressing")
    if args.press_other_arm and not (args.expert and (args.press_from_peak or args.press_after_reverse)):
        parser.error("closing with the other arm requires the expert and closing by pressing")
    if args.other_arm_close_grasp and not args.reset_before_close_grasp:
        parser.error("switching arms for closing requires resetting the opening arm")
    if args.edge_station is not None and not .035 <= args.edge_station <= .115:
        parser.error("edge station must be within the lid")
    if args.grasp_roll_pitch is not None:
        roll, pitch = args.grasp_roll_pitch
        if args.edge_station is None or roll not in (0., 180.) or not -70. <= pitch <= 70.:
            parser.error("recorded grasp requires an edge station, roll 0° or 180°, and pitch within 70°")
    if args.replay_diagnostic and args.replay_source is None:
        parser.error("--replay-diagnostic requires --replay-source")
    if args.planned_capture and (args.replay_source is None or args.no_video or args.replay_diagnostic):
        parser.error("--planned-capture requires five-camera replay of a physically valid plan")
    if args.skip_warmup_step and not args.planned_capture:
        parser.error("skipping the render warmup physics step requires planned capture")
    if args.replay_source is not None:
        args.replay_source = args.replay_source.resolve()
        args.replay_source.relative_to(ROOT)
        if any(args.layout_offset) or args.layout_yaw_deg:
            parser.error("replay uses the exact source layout")
    args.pinch_preopen_m=.018
    args.open_insertion_mm=0.
    args.open_insertion_start_deg=18.
    args.open_insertion_span_deg=30.
    args.open_preview_from_deg=65.
    args.open_coarse_until_deg=0.
    args.preferred_regrasp_station=None
    args.press_step_deg=4.
    args.front_grasp_inset_mm=0.
    args.front_grasp_normal_mm=0.
    args.side_grasp_lift_mm=0.
    args.side_grasp_inset_mm=0.
    args.release_clearance_hold_s=.4
    args.max_hinge_joint_excursion_rad=3.
    args.feedback_regrasp_at_deg=None
    args.regrasp_open_insertion_mm=None
    args.stop_at_measured_open_deg=None
    args.reverse_regrasp_press_at_deg=None
    args.feedback_close_press_at_deg=None
    args.reverse_close_press_at_deg=None
    args.press_min_seconds=.20
    args.release_small_retreat=False
    args.regrasp_approach_min_seconds=.80
    args.refresh_regrasp_contact=False
    args.recover_open_regrip=False
    args.open_regrip_at_deg=None
    args.preferred_regrasp_pitch_deg=None
    return args
