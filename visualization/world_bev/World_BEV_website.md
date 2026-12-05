# World BEV website

A static website on Cloudflare Pages: one thumbnail per drive. A click on a thumbnail opens a static page with a zoomable map in two modes:
the whole drive, and one of up to 5 frames with predictions. In frame mode a selector "Prediction method" picks the predictor: `kalman`, `kalman_speed` or `constant_velocity`.
A click on a car's box shows the car's info in a panel right of the map.
The legend and all text are HTML, not part of the SVG.

## Files

All in `visualization/world_bev/`. Run from the project folder:
`python -m visualization.world_bev.world_bev_site` (the site), `python -m visualization.world_bev.plot_world_bev` (one drive to `plots/`).

| File | Holds |
|---|---|
| `plot_world_bev.py` | geometry (numpy only), drawing (matplotlib), the SVG and thumbnail writers |
| `car_info.py` | numbers of the info panel: motion, sample, scores per predictor (numpy only, no drawing) |
| `world_bev_site.py` | data for the pages (legend entries, cards, info panel), renders the templates, builds the site |
| `templates/` | Jinja templates `base.html`, `index.html`, `drive.html`, `legend.html` (macros), `car_info.html` (info panel, included by `drive.html`); `style.css`, `map_zoom.js` copied as they are |

## SVG side: `plot_world_bev.py`

- Line widths, dot sizes and the dash pattern become named constants next to the colors. The HTML legend uses the same values.
  They are in points; on the site 1 point is 1 screen pixel at every zoom. Tracks 2 px, dots 3 to 6 px (see Zoom), the ego label 11 px, μ 2 px, 1σ 1.5 px.
  Frame view: the track after the frame 2 px without dots, μ dashed (6 px dash, 3 px gap), 1σ at 40 %,
  the μ end dot 7 px with a 1.5 px edge, the true end dot 7 px too.
  μ is wider than the track, so it shows on its own track.
- Two views. `draw_drive_view`: the ego and moving tracks, each parked car as one box at its mean position and mean yaw (`parked_pose`), no dots.
  `draw_frame_view`: only the cars at the frame as boxes, the whole tracks of the ego and moving ones among them. Parked cars without dots.
  `draw_tracks_at_frame`: each track up to the frame with dots, after it the line only, without dots, so μ shows on it.
  No track ids on the map: only the ego track has a label, "ego", at its end (`draw_ego_label`).
  Mean yaw: mean of the directions; over all 725 parked tracks no yaw is more than 14° from it.
- Direction arrows on the ego and moving tracks, both views (`draw_direction_arrows`): an arrowhead 9 px with a 0.8 px edge, on top of all tracks.
  On the dots white with an edge in the track's color, on the line after the frame in the track's color with a white edge.
  `direction_arrows(xy, spacing)`: one every `spacing` m along the track, the first at half of it. The direction is the step, not the yaw.
  Steps under 0.1 m (`STANDING_STEP`) do not count, so a standing car gets no arrows.
  `direction_arrow_spacing(tracks)`: 1 inch (`DIRECTION_ARROW_GAP`) on the 8-inch map of the whole drive; drive 0011: 14.7 m.
  The ego BEV (`plot_ego_bev.py`) uses 10 m. Thumbnails have no arrows: their lines are too thin.
  Each arrow is a group with the id `arrow_drive_<key>_<n>` or `arrow_frame_<frame>_<key>_<n>`, so JS can tell them from the track dots.
- Predictions: `draw_predictions` draws all 1σ ellipses first, then μ on top, dashed, with a white dot at the last step,
  then on top of all a dark dot at the true position of the last step (the true end dot). No true future line: the track after the frame shows it.
  Parked cars have no prediction and no true end dot on the map (`predictions_of_moving_cars`), only their box,
  even when they have a sample at the frame (157 parked cars at the page frames). The data and the metrics keep them.
- `site_map_svg(tracks, frames, predictions_world_by_frame)` → `MapSvg`: SVG text and the area it shows (m). The map fills the SVG, no ticks, no grid, transparent. No title, no legend.
  One axes per group on top of each other: `axes_drive`; per frame `axes_frame_<frame>` (frame view) and `axes_predictions_<frame>_<predictor>` per predictor (μ, 1σ, true end dots).
  The true end dots are the same for all predictors, but each predictions group has its own: JS keeps all dots there at their size.
  Each axes also takes the data boxes of all others, so all show the same area; if not, it stops.
- `world_bev_svg(tracks, frame, predictions_world)` → SVG text with axes, for `plots/`: the drive view, with `--frame` the frame view and the predictions of one predictor.
- `parked_panels_svg(parked_tracks)` → SVG text: the strip of parked panels, with titles. Only for `plots/`.
- `parked_panel_svg(track)` → SVG text: the panel of one parked car, without title, for the info panel.
- `error_chart_svg(seconds_ahead, errors, sigma_radii)` → SVG text: per predictor the error per output step (solid)
  and the 1σ radius toward the true position (dashed), for the info panel. No legend: the HTML has it.
- All return text, not a file: the site puts it into the page, `main` writes it to `plots/`.
- `write_thumbnail_png(png_path, tracks)`: the whole drive, no axes, no text, about 400 px wide.
  Thin lines and small dots (`THUMBNAIL_TRACK_LINE_WIDTH`, `THUMBNAIL_TRACK_DOT_SIZE`): with the map's sizes a whole drive becomes a thick band.
- `main`: one drive to `plots/`, SVG only.
- No full-size PNG any more.
- `draw_legend()` is removed. Title lines and the parked-car number move to HTML.

## Colors

| Mark | Color |
|---|---|
| map background (map, thumbnails, parked panels) | stone `#ebe9e3` |
| ego | black `#0b0b0b` |
| parked | gray `#898781` |
| moving | `TRACK_COLORS` in turn, by track id: blue, orange, aqua, green, violet, red |
| car at the frame, its track after the frame, μ, 1σ | the car's track color |
| μ end dot | white, edge in the car's track color |
| direction arrow | on the dots white, edge in the track color; after the frame the track color, white edge |
| true end dot | dark gray `#52514e` |
| grid | `#d5d3cc` |
| predictors in the error chart | `CHART_COLORS` in the order of `--predictors`: dark gray, blue, orange, aqua |

- `track_colors(tracks)`: track id → color, for the drawing functions.
- No yellow and magenta: too little contrast on stone. The order keeps tracks next in id order apart, also for colorblind readers.
- Legend: "moving vehicles" shows the first three colors. μ and 1σ have gray swatches, the tooltip says "in the vehicle's color".
  No legend entries for parked cars and car boxes: the boxes explain themselves.
- Parked panels: dots gray, the dashed 0.2 m circle dark gray.

## Vehicle boxes

- Each vehicle at the frame (frame view) and each parked car (drive view) is its box from above, at true size: outline and a light fill (`CAR_FILL_OPACITY`) in its color, and a line from its position (the middle of the box) to the middle of the front edge.
- The box is one polygon (fill and outline) in a group with the id `car_<view>_<key>`: view `drive` or `frame_<frame>`, key `ego` or the track id (`car_key()`).
  zorder 2, as the lines: the outline is on top of the tracks, as before.
- The box zooms with the map; its lines keep their width on screen. Track dots stay dots.
- Size: `VehicleTrack.length`, `width`, from the `l`, `w` columns. Ego: VW Passat B6, 4.765 × 1.82 m, written into the CSV by `data_prep/transform_vehicle_poses_to_world.py`.
  A track without a size gets `DEFAULT_CAR_LENGTH` × `DEFAULT_CAR_WIDTH` (4.0 × 1.6 m).

## HTML side: `world_bev_site.py`

- No HTML in Python: the text and markup are in the templates, Python passes data.
- Legend, one function per entry, each returns a `LegendEntry` (label, swatch lines, dots, ellipses; px) in the plot's colors and line widths,
  at their size on the map (`LEGEND_SCALE` 1):
  `legend_ego()`, `legend_moving()`, `legend_future_track()`, `legend_mu()`, `legend_true_end()`, `legend_sigma()`.
  `drive_legend_entries()`: ego, moving. `frame_legend_entries(with_sigma, output_steps, seconds_per_step)`: also the track after the frame (black line, no dots),
  "predicted μ, 15 frames ahead" (dashed line and white dot), "true position 15 frames ahead" (dark dot), 1σ.
  The 15 frames and 1.55 s (in the tooltips) come from the samples. μ and 1σ without the predictor's name: the selector shows it.
  1σ has the class `sigma-entry`; it is hidden while a predictor without σ (`predictors_without_sigma()`) is selected.
  - Pieces: `swatch_line()`, `swatch_dot()`, `swatch_ellipse()`. The macros in `legend.html` draw them.
- `drive.html`: title, mode selector, prediction method selector, legend per mode, the map SVG inlined and zoomable, the info panel.
- Info panel: `car_panels()` → `CarPanels`: the info of all parked cars of the drive, and of the ego car and the moving cars at each frame
  (`car_info.ParkedCarInfo`, `car_info.MovingCarInfo`), and the SVGs of the jitter panels and error charts by car key.
  The key of a parked car is `car_key()`, of a car at a frame `<frame>_<car_key()>`: the motion, sample and scores depend on the frame.
- Frames per drive: the first is `frame_with_most_turning_samples()`, the page opens with it.
  `additional_frames()` adds up to `MAX_ADDITIONAL_FRAMES` (4), greedy, spread over the drive:
  - Candidates: frames of t with at least `MIN_MOVING_CARS` (2) moving samples, the ego car counted, at least `MIN_SECONDS_BETWEEN_FRAMES` (4 s) from the first frame.
  - Choose: the earliest and the latest candidate, then the candidate farthest from its nearest chosen frame (the first frame included), if tied the earliest.
  - Drop: while two chosen frames are less than 4 s apart, drop the additional frame in such a pair with the smallest sum of distances to the other chosen frames.
  - 104 frames on 36 pages: 12 drives keep only the first frame, 11 get all 4 more.
  - `FrameEntry` per frame: the frame, its vehicle count and the ego car's position, for the selector and the title.
  `chart_legend_entries()`: "error" and "1σ toward the true position", gray. `legend_chart_predictor()`: the predictor's line in the chart, before its name.
- `index.html`: a grid of thumbnails (`DriveCard`), each a link to its drive page.
- `main`: loops over all drives, picks the frames, renders the pages, copies `style.css` and `map_zoom.js`.
  `--predictors` (default `kalman kalman_speed constant_velocity`): the predictions to show, one selector entry each.
  `PREDICTOR_NAMES`: the name of each predictor in the selector; `main` stops for a predictor without a name.

## Site

One folder per website under `site/`, this one in `site/world_bev/`:

```
site/world_bev/index.html
site/world_bev/style.css
site/world_bev/map_zoom.js
site/world_bev/drives/drive_<number>.html
site/world_bev/thumbnails/drive_<number>.png
```

- File names without the date: all drives are from 2011_09_26. `main` stops if two drives get the same name.

- 37 drive pages, 1.0 MB on average, the largest 2.8 MB (drive 0057, 5 frames; 520 kB gzipped). Cloudflare Pages allows 25 MiB per file.
- Zoom: mouse wheel zooms, dragging pans, on the inlined SVG.
  Lines and dots keep their size on screen, 1 SVG unit is 1 px: CSS `vector-effect: non-scaling-stroke` for lines,
  and on every zoom, JS scales the dot shapes (in `<defs>`, used by every dot) by 1 / real zoom (screen px per SVG unit).
  The μ end dots and the true end dots are the only dots in the `axes_predictions_*` groups: JS scales them by 1 / real zoom only,
  so they stay 7 px. The dashes of μ keep their length on screen too (`vector-effect: non-scaling-stroke`).
  The direction arrows (`arrow_*` groups, one shape each) by `ARROW_SCALE` (1.5) / real zoom only, so they stay 13.5 px and do not shrink with the dots.
  On the site they are 1.5 × their size in the SVG (9 px): 9 px was too small there.
  Their gap is in metres, so it grows on screen when zooming in.
  The track dots, in `axes_drive` and `axes_frame_*`, also get the dot size below.
  A CSS transform on those shapes did not reach the dots in Chrome; the `transform` attribute does.
  Dot size on screen: half the on-screen distance between two dots, between 3 px (`SMALLEST_DOT_PIXELS`) and `TRACK_DOT_SIZE` (6 px).
  The distance is `median_dot_step(tracks)` × px per metre: the median step between two frames of the ego and moving tracks, without steps under 0.1 m (standing).
  `data-dot-step`, `data-dot-size` on `#map`. Median steps of the drives: 0.20 m (0052) to 1.86 m (0027).
  Example drive 0023 (0.94 m): start view 10.6 px/m, dots 5 px; whole drive 1.5 px/m, dots 3 px.
  The ego label: matplotlib writes it as glyphs in a group with `translate(x y) scale(s -s)`. On every zoom JS shrinks the group by 1 / real zoom
  around the track end; the end is (x, y) minus `EGO_LABEL_OFFSET` (`data-label-offset` on `#map`).
- Map modes: `data-mode="drive"` or `"frame"` on `.map-page`, in frame mode also `data-frame="<frame>"`.
  CSS hides the other mode's title, legend (`.drive-only`, `.frame-only`) and SVG groups (`#axes_drive`, `axes_frame_*`).
  `drive.html` writes rules per frame into the page head: they hide `#axes_frame_<frame>` and the vehicle count (`.frame-<frame>`) unless `data-frame` is that frame.
  The mode selector, a `<select>` with "Whole drive" and one entry per frame in frame order, is under the drive name, as the prediction method selector is under its label.
  The values are `drive` or the frame number; each frame entry has its ego car's position (`data-ego-x`, `data-ego-y`).
  JS sets `data-mode` and `data-frame` on change, and on page load from the selected entry: after a reload Firefox keeps it.
  All groups show the same area. "Whole drive" keeps the view; a frame moves the view to its ego car, the zoom stays.
  Page load: frame mode, the first frame. Drives without samples: drive mode only, no selector.
- Prediction method selector: `data-predictor` on `.map-page`, a `<select>` after the vehicle count, the label "Prediction method:" above it, both in the h1 font at 16 px, only in frame mode.
  The whole drive page title is 16 px, bold (`.page-head h1`): drive name, vehicle count, the label, and the text of a drive without samples. Both selectors dark at 16 px, their lists of entries light.
  Entries "Kalman, fixed process variance", "Kalman, speed-dependent process variance" and "Constant velocity" (`PREDICTOR_NAMES`).
  `drive.html` writes one CSS rule per frame and predictor into the page head: it hides `#axes_predictions_<frame>_<predictor>` unless `data-frame` is that frame and `data-predictor` that predictor.
  It also writes one rule per predictor without σ: it hides `.sigma-entry` in the legend while `data-predictor` is that predictor.
  `style.css` cannot do this: it cannot match the attribute value to the group id. `style.css` hides all predictions groups in drive mode.
  The selector is the same for all frames.
  JS sets `data-predictor` on change, and on page load from the selected entry: after a reload Firefox keeps it. All groups show the same area, so the view stays where it is.
- Zoom and drag limit: the view stays inside the scene's box plus 10 m (`SCENE_MARGIN_METRES` in JS).
  The box is everything drawn in both views without the labels (matplotlib's `dataLim`), `data-scene-*` on `#map`. The same box in both modes.
  Zoomed out at most, the whole box fits into the map. Where the box is narrower than the view, it stays in the middle.
  The smallest zoom is set again after every resize; svg-pan-zoom's `beforePan` corrects every pan.
- Start view (load, refresh, window resize): the ego car at the selected frame in the middle, 60 m on the shorter side (`START_VIEW_METRES` in JS).
  The ego position comes from the frame's entry in the mode selector; with "Whole drive" selected, from the frame selected before
  (on page load, the frame selected in the HTML). Without it (no samples) or for a smaller drive: the whole drive.
  Reset shows the whole drive.
- Axes and grid: not in the map SVG, so they do not zoom away. Two empty `<svg>` strips (left, bottom) and a grid `<svg>` behind the transparent map.
  On every pan and zoom (`onUpdatedCTM`), JS works out the visible metres from the map limits (`data-` attributes on `#map`) and redraws ticks and grid lines,
  one step of 1, 2 or 5 × 10ⁿ m, at least 80 px apart.
- Drive page height: the top (heading, legend, map with axes, hint) fills the window, the map takes the height left, at least 300 px.
  The heading has the drive name and the vehicle count in one line with the mode selector under them on the left and "All drives" on the right. The map takes 2/3 of the width, "x East (m)" is right of the x axis, level with the tick numbers.
  Under 700 px window width: the map takes the whole width, "x East (m)" below the x axis.
  Under the map the hint and "Parked cars: 6 of 7 under 0.2 m RMS", plain text.
- Info panel: right of the map, in the column of "x East (m)", as high as the map; it scrolls if the info is taller.
  Under 700 px it lies over the bottom of the window (at most half its height), only while a car is shown.
  - A click on a car's box shows its block and marks the box: fill opacity 0.5 and the outline 3 px wide (class `selected`).
    Parked cars in both modes, block `car_info_<key>`; the ego car and the moving cars only in frame mode, where they are boxes,
    block `car_info_<frame>_<key>`. JS looks for the frame's block first, then the parked one.
  - The mouse over a box: fill opacity 0.5. Only with `@media (hover: hover)`: on touch screens the hover stays after a tap.
  - Wide screens: the page load and a change to a frame show the info of the frame's ego car (box `car_frame_<frame>_ego`).
    Not under 700 px: there the panel would hide the bottom of the map.
  - Under 700 px: "Tap a car for its details." in the bottom left corner of the map, until the first click on a car.
    Clicks go through it. Bottom left: the zoom buttons are bottom right.
  - Press and release less than 4 px apart (`CLICK_MOVE_PIXELS`) is a click, else a drag of the map.
    Pointer events, not `click`: svg-pan-zoom calls preventDefault on touchstart, so a touch gives no click.
    A double click on a car shows its info and zooms in, as before.
  - Track lines, μ, 1σ, direction arrows and labels have `pointer-events: none`: a click on them reaches the box below.
  - Closes with ×, Escape, a click on the empty map, and a change of the mode or frame (the boxes there have other ids;
    on wide screens a frame then shows its ego car).
  - Titles without the track id: "Parked car", "Moving van", "Ego car" (type in small letters).
  - Parked car: size, frames, RMS and largest distance from the mean, the jitter panel (1 m × 1 m, the 0.2 m circle).
  - Ego and moving car: size, frames; "Whole track": distance driven, mean and max speed;
    "At frame N": speed, acceleration, yaw rate, distance to the ego car, then the sample with t at the frame: window, displacement, yaw change.
    The positions are raw, so the motion values are differences between the positions
    5 frames before and after (`MOTION_HALF_WINDOW_FRAMES`), about 1 s apart.
    Per predictor: ADE, FDE; with σ also NLL, 1σ coverage, 1σ forward and sideways at the last step;
    for `kalman_speed` the speed group at t and the filter's speed, which picks it.
    The block of the selected predictor has a dark left border (one rule per predictor in the page head, as for the groups).
    The error chart. Without a sample: no sample line, no predictions, no chart.
  - Parked cars have no predictions in the panel, even with a sample.
- Names: "drive 0011". Index cards: track count and the first frame, "frame 11 + 4 more" if there are more; no split.
  Drive page title in two lines, "/" marks the second: drive mode "Drive 0023 / [Whole drive]";
  frame mode "Drive 0023 with 6 vehicles visible. Prediction method: / [Frame 67] [selector]", the vehicle count of the selected frame;
  the frame number only in the mode selector;
  without samples "Drive 0048. No samples, so no predictions."
  Legend always in one line, scrolls sideways on narrow screens. Short labels; the longer text is a tooltip (`LegendEntry.tooltip`).

## Decisions (2026-11-26)

1. Frame per drive: the frame with the most turning samples; if tied, the most samples, then the earliest. Drive 0011 gives frame 98.
   Drive 0048 has no samples: its page shows the map without predictions.
2. Zoom code: svg-pan-zoom 3.6.1 from a CDN.
3. `site/`: in `.gitignore`.
   2026-11-26: the site moved into `site/world_bev/`, so other websites can follow.
   2026-12-01: uploaded in the Cloudflare dashboard, Pages project `kitti-bev-predictions`, by hand (no wrangler, no Git link).
   The upload is the `site/world_bev` folder, so its files are at the top level: https://kitti-bev-predictions.pages.dev/. Steps in the README.
4. Parked panels on the drive page: kept under the map, as the 0.2 m check.

## Decisions (2026-11-27)

1. File names without the date: `drive_0011.html`, `drive_0011.png`.
2. One color per moving track, parked gray, μ and 1σ in the car's color.
3. Map background stone `#ebe9e3`, chosen from 8 light colors. A dark map was tried too: the colors stand out more, but it needs changes in many places.
4. Vehicles at the frame as boxes instead of dots. The size goes into `VehicleTrack`, not only into the visualization.

## Decisions (2026-11-28)

1. Marks in screen pixels at every zoom: tracks 2 px, dots 6 px, labels 11 px. μ 3 px, so it is not hidden by its own track.
   Legend at the map's sizes. Thumbnails keep their thin lines.
2. Track labels in the track's color.
3. Zoom and drag limited to the scene's box plus 10 m. Zoomed out at most, the whole box fits; Reset still shows the whole drive.
4. Taller map: "All drives" on the heading line, the map 2/3 of the width with "x East (m)" beside the x axis.
5. Two map modes with a switch. Whole drive: ego and moving tracks, parked cars as boxes at their mean pose, no predictions.
   Frame: only the cars at the frame and the tracks of the moving ones, with the predictions. Parked cars never have dots on the map.
   One SVG with a group per mode, not two SVGs: one svg-pan-zoom, the view stays when switching. Thumbnails unchanged.

## Decisions (2026-11-29)

1. Dot size depends on zoom: zoomed out, 6 px dots merged into a thick band. Half the distance between two dots, 3 to 6 px.
   The distance from the drive's median step, not a fixed size in metres: steps differ 9 times between drives.

## Decisions (2026-11-30)

1. Two predictors on the site, `kalman` and `kalman_speed`, with a switch in frame mode. One SVG group per predictor, as for the modes:
   one svg-pan-zoom, the view stays when switching. The true futures are the same for all predictors, so they are in `axes_frame`.
2. Legend: "μ" and "1σ per step" without the predictor's name.
3. The switch became a selector "Prediction method", the label above it. Names say what differs, the process variance:
   "fixed variance" could be read as a fixed 1σ, but 1σ grows with the step in both. No prediction count in the title,
   no "Frame 67" in the text: the switch shows it.
4. The parked panels below the map are gone. A click on a car's box shows its info in a panel right of the map instead:
   parked cars their jitter panel, the ego and moving cars their motion, sample and scores per predictor.
   Single click, not double click (it zooms in) or right click (it hides the browser menu, and touch screens have none).
   A panel beside the map, not a pop-up over it: it does not hide the car and its prediction.
5. Error chart: `kalman` and `kalman_speed` have the same μ, so the same error. Each predictor also has its 1σ radius toward
   the true position, dashed, so the difference shows. The first predictor's error line is wider, so it shows under the second.
6. No track ids, neither on the map nor in the info panel; the parked strip in `plots/` has no ids in its titles either.
   Only the ego track keeps its label "ego". The terminal table of `plot_world_bev.py` keeps the ids.
   Info panel titles start with "Parked" or "Moving". The parked limit (`PARKED_SPREAD`, 1 m) stays:
   tracks just above it, as track 16 of drive 0011 (1.38 m), are moving cars with a track.

## Decisions (2026-12-01)

1. The mode switch "Whole drive | Frame 67" became a selector under the drive name, in the style of the prediction method selector.
2. Up to 4 more frames per drive, each an entry in the mode selector. Frames with at least 2 moving cars, the ego car counted,
   spread over the drive, at least 4 s apart. Greedy, not the best spread. N = 2 gives 104 frames, N = 3 only 71.
   Candidates within 4 s of the first frame are left out before choosing: else an end next to it was dropped with nothing in its place.
   A change to a frame moves the view to its ego car: frames 4 s apart can be 40 m and more apart.
3. Constant velocity as a third prediction method, last in the selector, so the page still opens with `kalman`.
   It has no σ: μ only on the map, ADE and FDE only in the info panel, and only the error line in the chart (orange).
   Its μ differs from the Kalman μ, so its error line shows apart. "1σ per step" leaves the legend while it is selected.
   The pages grow little, about 1 %: μ lines without ellipses.
4. μ was hard to see: it lay on the car's own track after the frame, whose dots are wider than μ, in the same color.
   Now in frame view the track after the frame is thin and faint, without dots; the ellipses are lighter and under μ;
   μ ends in a white dot, which also shows a standing car (the dot in its box). A halo under μ was tried and dropped:
   with the faint track it adds little, and it cut a light stripe through the car's box.
   The pages became smaller, 38.3 MB to 35.5 MB in all: no dots on the track after the frame.
5. The dashed true future is gone: it lay on the track after the frame, the same positions. Instead a dark dot marks the true position
   15 frames ahead, on top of μ's white dot: the distance between the two is the FDE, and on a perfect prediction the dark dot sits in the white one.
   The track after the frame is bolder again, 2 px at 50 %, still without dots. Legend: "predicted μ, up to 15 frames ahead"
   and "true position 15 frames ahead".
6. μ dashed: predicted, while the solid track after the frame is measured. The true end dot 7 px, as the μ end dot:
   on a perfect prediction the dark dot covers the white one, only a thin rim in the car's color shows.
7. The track after the frame at full opacity, μ 2 px as the tracks. The dashes stay 6 px with 3 px gaps.

## Decisions (2026-12-05)

1. Arrows on the tracks show the direction of travel, in all views. Three mock-ups on frame 150 of drive 0011:
   a white ">" on the dots (easy to see zoomed out), filled arrowheads in the track color with a white edge (cleaner zoomed in),
   and a mix of both. The mix won: white arrowheads on the dots, arrowheads in the track color on the line after the frame.
   A ">" inside the 2 px track would be too small, so the arrows are 1.5 × the dots, on top.
2. The gap is in metres along the track, not in frames, so slow and fast cars get the same gap. No legend entry.
3. On the site the arrows are 13.5 px, 1.5 × the 9 px of the plots: 9 px was too small there. Only JS scales them, the SVG keeps 9.
4. Legend "predicted μ, 15 frames ahead", no more "up to". The tooltip still says μ is per step.
