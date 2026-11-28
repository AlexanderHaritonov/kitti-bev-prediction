# World BEV website

A static website on Cloudflare Pages: one thumbnail per drive. A click on a thumbnail opens a static page with a zoomable SVG of one frame with Kalman predictions.
The legend and all text are HTML, not part of the SVG.

## Files

All in `visualization/world_bev/`. Run from the project folder:
`python -m visualization.world_bev.world_bev_site` (the site), `python -m visualization.world_bev.plot_world_bev` (one drive to `plots/`).

| File | Holds |
|---|---|
| `plot_world_bev.py` | geometry (numpy only), drawing (matplotlib), the SVG and thumbnail writers |
| `world_bev_site.py` | data for the pages (legend entries, cards), renders the templates, builds the site |
| `templates/` | Jinja templates `base.html`, `index.html`, `drive.html`, `legend.html` (macros); `style.css`, `map_zoom.js` copied as they are |

## SVG side: `plot_world_bev.py`

- Line widths, dot sizes and the dash pattern become named constants next to the colors. The HTML legend uses the same values.
  They are in points; on the site 1 point is 1 screen pixel at every zoom. Tracks 2 px, dots 6 px, labels 11 px, μ 3 px, 1σ 1.5 px.
  μ is wider than the track, so it shows on its own track.
- `world_bev_svg(tracks, frame, predictions_world, with_axes)` → `MapSvg`: SVG text and the area it shows (m). Tracks, cars at the frame, predictions. No title, no legend.
  Site: `with_axes=False`, the map fills the SVG, no ticks, no grid, transparent. `plots/`: with axes.
- `parked_panels_svg(parked_tracks)` → SVG text: the strip of parked panels. A separate SVG, so it does not zoom with the map.
- Both return text, not a file: the site puts it into the page, `main` writes it to `plots/`.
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
| car at the frame, μ, 1σ, track label | the car's track color |
| true future | dark gray `#52514e` |
| grid | `#d5d3cc` |

- `track_colors(tracks)`: track id → color, for the drawing functions.
- No yellow and magenta: too little contrast on stone. The order keeps tracks next in id order apart, also for colorblind readers.
- Track labels in aqua, orange and parked gray have low contrast on stone (2.3 to 3 : 1; text normally needs 4.5 : 1).
- Legend: "moving vehicles" shows the first three colors. μ, 1σ and "vehicle at the frame" have gray swatches, the tooltip says "in the vehicle's color".
- Parked panels: dots gray, the dashed 0.2 m circle dark gray.

## Vehicles at the frame

- Each vehicle at the frame is its box from above, at true size: outline and a light fill (`CAR_FILL_OPACITY`) in its color, and a line from its position (the middle of the box) to the middle of the front edge.
- The box zooms with the map; its lines keep their width on screen. Track dots stay dots.
- Size: `VehicleTrack.length`, `width`, from the `l`, `w` columns. Ego: VW Passat B6, 4.765 × 1.82 m, written into the CSV by `data_prep/transform_vehicle_poses_to_world.py`.
  A track without a size gets `DEFAULT_CAR_LENGTH` × `DEFAULT_CAR_WIDTH` (4.0 × 1.6 m).

## HTML side: `world_bev_site.py`

- No HTML in Python: the text and markup are in the templates, Python passes data.
- Legend, one function per entry, each returns a `LegendEntry` (label, swatch lines, dots, ellipses; px) in the plot's colors and line widths,
  at their size on the map (`LEGEND_SCALE` 1):
  `legend_ego()`, `legend_moving()`, `legend_parked()`, `legend_car_at_frame()`, `legend_mu(predictor)`, `legend_sigma(predictor)`, `legend_true_future()`.
  - Pieces: `swatch_line()`, `swatch_dot()`, `swatch_ellipse()`. The macros in `legend.html` draw them.
- `drive.html`: name and track count, frame line, legend, the map SVG inlined and zoomable, the parked panels below.
- `index.html`: a grid of thumbnails (`DriveCard`), each a link to its drive page.
- `main`: loops over all drives, picks the frame, renders the pages, copies `style.css` and `map_zoom.js`.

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

- About 37 drive pages, about 0.5 MB each. Cloudflare Pages allows 25 MiB per file.
- Zoom: mouse wheel zooms, dragging pans, on the inlined SVG.
  Lines and dots keep their size on screen, 1 SVG unit is 1 px: CSS `vector-effect: non-scaling-stroke` for lines,
  and on every zoom, JS scales the dot shapes (in `<defs>`, used by every dot) by 1 / real zoom (screen px per SVG unit).
  A CSS transform on those shapes did not reach the dots in Chrome; the `transform` attribute does.
  Track labels: matplotlib writes each as glyphs in a group with `translate(x y) scale(s -s)`. On every zoom JS shrinks the group by 1 / real zoom
  around the track end; the end is (x, y) minus `TRACK_LABEL_OFFSET` (`data-label-offset` on `#map`).
- Zoom and drag limit: the view stays inside the scene's box plus 10 m (`SCENE_MARGIN_METRES` in JS).
  The box is everything drawn without the labels (matplotlib's `dataLim`), `data-scene-*` on `#map`.
  Zoomed out at most, the whole box fits into the map. Where the box is narrower than the view, it stays in the middle.
  The smallest zoom is set again after every resize; svg-pan-zoom's `beforePan` corrects every pan.
- Start view (load, refresh, window resize): the ego car at the frame in the middle, 60 m on the shorter side (`START_VIEW_METRES` in JS).
  The ego position comes as `data-ego-x`, `data-ego-y` on `#map`. Without it (no samples) or for a smaller drive: the whole drive.
  Reset shows the whole drive.
- Axes and grid: not in the map SVG, so they do not zoom away. Two empty `<svg>` strips (left, bottom) and a grid `<svg>` behind the transparent map.
  On every pan and zoom (`onUpdatedCTM`), JS works out the visible metres from the map limits (`data-` attributes on `#map`) and redraws ticks and grid lines,
  one step of 1, 2 or 5 × 10ⁿ m, at least 80 px apart.
- Drive page height: the top (heading, legend, map with axes, hint) fills the window, the map takes the height left, at least 300 px.
  The heading line has "All drives" on the right. The map takes 2/3 of the width, "x East (m)" is right of the x axis, level with the tick numbers.
  Under 700 px window width: the map takes the whole width, "x East (m)" below the x axis.
  The parked panels are below, one scroll down; a link under the map ("Parked cars: 6 of 7 under 0.2 m RMS ↓") leads there.
- Names: "drive 0011". Index cards: track count and frame, no split.
  Drive page: name, frame and counts in one line, "Drive 0023. Frame 67 with 6 vehicles visible, 3 Kalman predictions."
  Legend always in one line, scrolls sideways on narrow screens. Short labels; the longer text is a tooltip (`LegendEntry.tooltip`).

## Decisions (2026-11-26)

1. Frame per drive: the frame with the most turning samples; if tied, the most samples, then the earliest. Drive 0011 gives frame 98.
   Drive 0048 has no samples: its page shows the map without predictions.
2. Zoom code: svg-pan-zoom 3.6.1 from a CDN.
3. `site/`: in `.gitignore`, uploaded with `wrangler pages deploy site`.
   2026-11-26: the site moved into `site/world_bev/`, so other websites can follow. Deployed from `site/`, it is under `/world_bev/`.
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
