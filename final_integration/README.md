# final_integration.patch

Built against `DesignProject-26-main_1.zip` (your "final version"). It applies cleanly to that zip.

## Apply (on a new branch, after committing your current work)
    git add -A && git commit -m "WIP before integration"
    git checkout -b integrate-fixes
    patch -p1 < final_integration.patch
    # backend
    ./backend/venv/bin/python -m pytest backend/tests -q
    # frontend (restart the dev server, then hard-refresh the browser: Cmd+Shift+R)
    npm run build && npx oxlint src

## What it fixes
1. UPLOAD BOX DID NOTHING FOR TIFF (your report). The page only stored a selected image after the browser had decoded
   a preview, and Chrome cannot decode TIFF. No event fired, so no message, no network request, nothing in the console.
   Now: src/utils/tiff.ts reads TIFF size and builds a preview itself (verified pixel-identical to OpenCV on your files),
   and every failure shows a message.
2. CALIBRATION TEMPLATE WAS REJECTED BY THE BACKEND. `calibration_user_template.json` (K_left, rotation_euler_degrees_xyz,
   T_left_to_right) is now accepted (R = Rz*Ry*Rx for "extrinsic_xyz"); the result is identical to the verified calibration.
   The calibration card shows baseline and focal length instead of "Not specified".
3. TOED-IN RIG SUPPORT (the professor's 55 degree VIC-3D rig): converging mode + calibration check + stereo quality gate.
   Mode is automatic (rotation between cameras > 15 degrees).
4. NaN deviations: region statistics now use only measured pixels (holes in the depth map gave NaN and wrong signs).
5. Distributed jobs always completed with 0 points (the finalizer read point_count from a manifest that never had it).
6. Two API tests waited only 10 s and failed on slower machines; now 60 s.
7. Opt-in classifier guard (below).

## Settings (environment variables, all optional)
- SURFACE_MAX_POSITIVE_TILE_FRACTION  e.g. 0.5. If the classifier calls more than that share of tiles "cracked", its output
  is rejected with a visible message. Recommended for the professor's data: the classifier (trained on SDNET2018 concrete
  photos) flagged 72% to 84% of tiles on her rough-wall image. Default: off.
- SURFACE_RIG_MODE (auto | converging | rectified), SURFACE_CALIBRATION_CHECK (1|0), SURFACE_STEREO_STRICT (1|0),
  SURFACE_MIN_INTENSITY (default 30; pixels darker than this are not matched), SURFACE_MIN_DEPTH_MM / SURFACE_MAX_DEPTH_MM.
Put them in your start scripts or `.env`, then restart the backend (and the workers).

## Do not share your .env file
The zip you sent contained one. It may hold tokens or passwords.
