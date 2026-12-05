// Zoom and pan of the map on a drive page, with svg-pan-zoom.
// Mark sizes in the SVG are screen pixels at every zoom.
// Lines: style.css. Dots: on every zoom, each dot shape shrinks by the real zoom (screen px per SVG unit),
// and zoomed out also by dotPixels(), so that the dots do not merge into a thick band.
// matplotlib draws all dots of a line from one shape in <defs>; a CSS transform on it does not reach the dots in Chrome.
// The end dots of μ (in the predictions groups) only shrink by the real zoom: they keep their size on screen.
// The direction arrows on the tracks (groups arrow_*) too, at ARROW_SCALE times their size in the SVG.
// The ego label (the only label on the map): it shrinks by the real zoom around the track end.
// The view stays inside the scene's box plus SCENE_MARGIN_METRES.
// The axes and the grid are not in the map SVG: they are drawn here again on every pan and zoom.
// Mode selector: "Whole drive" or one of the frames. The map SVG has a group for the drive and one per frame,
// all show the same area; style.css and the rules in the page head hide the others.
// A change to a frame moves the view to its ego car, the zoom stays. "Whole drive" keeps the view.
// Prediction method selector: one group per frame and predictor, the same area too; the rules in the page head hide the others.
// Info panel: a click on a car's box shows the car's info next to the map.
// On wide screens a frame opens with the info of its ego car.
var SVG_NAMESPACE = "http://www.w3.org/2000/svg";
var PIXELS_BETWEEN_TICKS = 80;  // smallest distance between two ticks on screen
var TICK_LENGTH = 5;
var START_VIEW_METRES = 60;  // at the start the shorter side of the map shows this much
var SCENE_MARGIN_METRES = 10;
var SMALLEST_DOT_PIXELS = 3;  // zoomed out: a bit more than the 2 px track line
var DOT_PART_OF_STEP = 0.5;  // dot diameter: this part of the distance between two dots on screen
var ARROW_SCALE = 1.5;  // direction arrows on screen: 9 px in the SVG, 13.5 px here
var CLICK_MOVE_PIXELS = 4;  // a pointer that moved more between press and release dragged the map

var mapElement = document.getElementById("map");
var map = mapElement.querySelector("svg");
var xMin = Number(mapElement.dataset.xMin);
var xMax = Number(mapElement.dataset.xMax);
var yMax = Number(mapElement.dataset.yMax);
// the box the view stays in
var boxLeft = Number(mapElement.dataset.sceneXMin) - SCENE_MARGIN_METRES;
var boxRight = Number(mapElement.dataset.sceneXMax) + SCENE_MARGIN_METRES;
var boxBottom = Number(mapElement.dataset.sceneYMin) - SCENE_MARGIN_METRES;
var boxTop = Number(mapElement.dataset.sceneYMax) + SCENE_MARGIN_METRES;
var xAxis = document.getElementById("x-axis");
var yAxis = document.getElementById("y-axis");
var grid = document.getElementById("map-grid");
var dotShapes = map.querySelectorAll('g[id^="axes_drive"] > g[id^="line2d"] > defs > path, ' +
                                     'g[id^="axes_frame"] > g[id^="line2d"] > defs > path');  // track dots
var endDotShapes = map.querySelectorAll('g[id^="axes_predictions"] > g[id^="line2d"] > defs > path');  // μ end dots
var arrowShapes = map.querySelectorAll('g[id^="arrow_"] > defs > path');  // direction arrows, one shape each
var dotSize = Number(mapElement.dataset.dotSize);  // diameter the dots are drawn with, SVG units; also the largest on screen
var dotStep = Number(mapElement.dataset.dotStep);  // metres between two dots of a moving track (median of the drive)
var panZoom = null;
var mapPage = document.querySelector(".map-page");
var modeSelect = document.querySelector(".mode-select select");  // null: drive without samples

// The ego car at a frame: the start view and a change to the frame centre on it. Each frame entry has its position.
// "Whole drive" keeps the ego car of the frame before; on page load that is the frame selected in the HTML.
var hasEgo = false;
var egoX = 0;
var egoY = 0;

function setEgo(option) {
    hasEgo = "egoX" in option.dataset;
    egoX = Number(option.dataset.egoX);
    egoY = Number(option.dataset.egoY);
}

if (modeSelect !== null) {
    for (var o = 0; o < modeSelect.options.length; o++) {
        if (modeSelect.options[o].defaultSelected) {
            setEgo(modeSelect.options[o]);
        }
    }
    if (modeSelect.value !== "drive") {
        setEgo(modeSelect.options[modeSelect.selectedIndex]);  // after a reload Firefox keeps the selected entry
    }
}

// matplotlib draws each label as glyph shapes in a group with transform="translate(x y) scale(s -s)".
// (x, y) is the track end, labelOffset points to the right and up (SVG y points down).
var labelOffset = Number(mapElement.dataset.labelOffset);
var labelGroups = map.querySelectorAll('g[id^="text_"] > g');
var labelEndsX = [];
var labelEndsY = [];
var labelScales = [];
for (var i = 0; i < labelGroups.length; i++) {
    var transforms = labelGroups[i].transform.baseVal;
    var translate = transforms.getItem(0).matrix;
    var scale = transforms.getItem(1).matrix;
    labelEndsX.push(translate.e - labelOffset);
    labelEndsY.push(translate.f + labelOffset);
    labelScales.push(scale.a);
}

// Dot diameter on screen: DOT_PART_OF_STEP of the distance between two dots, between SMALLEST_DOT_PIXELS and dotSize.
function dotPixels() {
    var pixels = DOT_PART_OF_STEP * dotStep * currentPixelsPerMetre();
    return Math.min(Math.max(pixels, SMALLEST_DOT_PIXELS), dotSize);
}

// Labels and μ end dots the same size on screen at every zoom: 1 SVG unit is 1 screen pixel.
// Arrows ARROW_SCALE times that. Track dots dotPixels() on screen.
function keepMarkSizes() {
    if (panZoom === null) {
        return;
    }
    var scale = 1 / panZoom.getSizes().realZoom;
    var dotScale = scale * dotPixels() / dotSize;
    for (var i = 0; i < dotShapes.length; i++) {
        dotShapes[i].setAttribute("transform", "scale(" + dotScale + ")");
    }
    for (var k = 0; k < endDotShapes.length; k++) {
        endDotShapes[k].setAttribute("transform", "scale(" + scale + ")");
    }
    for (var a = 0; a < arrowShapes.length; a++) {
        arrowShapes[a].setAttribute("transform", "scale(" + scale * ARROW_SCALE + ")");
    }
    for (var j = 0; j < labelGroups.length; j++) {
        labelGroups[j].setAttribute("transform",
            "translate(" + labelEndsX[j] + " " + labelEndsY[j] + ") scale(" + scale + ") " +
            "translate(" + labelOffset + " " + -labelOffset + ") scale(" + labelScales[j] + " " + -labelScales[j] + ")");
    }
}

// The smallest step of 1, 2 or 5 times a power of ten that is at least minimumStep.
function tickStep(minimumStep) {
    var power = Math.pow(10, Math.floor(Math.log10(minimumStep)));
    var factors = [1, 2, 5, 10];
    for (var i = 0; i < factors.length; i++) {
        if (factors[i] * power >= minimumStep) {
            return factors[i] * power;
        }
    }
    return 10 * power;
}

// All multiples of step between low and high.
function tickValues(low, high, step) {
    var values = [];
    for (var k = Math.ceil(low / step); k * step <= high; k++) {
        values.push(k * step);
    }
    return values;
}

function tickText(value, step) {
    var decimals = Math.max(0, -Math.floor(Math.log10(step)));
    var text = value.toFixed(decimals);
    if (Number(text) === 0) {
        text = (0).toFixed(decimals);  // no "-0"
    }
    return text;
}

function addLine(parent, className, x1, y1, x2, y2) {
    var line = document.createElementNS(SVG_NAMESPACE, "line");
    line.setAttribute("class", className);
    line.setAttribute("x1", x1);
    line.setAttribute("y1", y1);
    line.setAttribute("x2", x2);
    line.setAttribute("y2", y2);
    parent.appendChild(line);
}

function addText(parent, x, y, anchor, text) {
    var label = document.createElementNS(SVG_NAMESPACE, "text");
    label.setAttribute("x", x);
    label.setAttribute("y", y);
    label.setAttribute("text-anchor", anchor);
    label.setAttribute("dominant-baseline", "middle");
    label.textContent = text;
    parent.appendChild(label);
}

// Screen pixels per metre at the current zoom.
function currentPixelsPerMetre() {
    var sizes = panZoom.getSizes();
    // the map SVG fills its axes, so its viewBox width is xMax - xMin metres
    return sizes.realZoom * sizes.viewBox.width / (xMax - xMin);
}

// Zoom out at most until the whole box fits into the map. Again after every resize.
function setZoomLimit() {
    var sizes = panZoom.getSizes();
    // zoom 1 of svg-pan-zoom: the whole SVG fits into the map
    var fitPixelsPerMetre = Math.min(sizes.width / sizes.viewBox.width, sizes.height / sizes.viewBox.height) *
                            sizes.viewBox.width / (xMax - xMin);
    var smallestPixelsPerMetre = Math.min(sizes.width / (boxRight - boxLeft), sizes.height / (boxTop - boxBottom));
    panZoom.setMinZoom(smallestPixelsPerMetre / fitPixelsPerMetre);
}

// The pan that keeps the view inside the box. Where the box is narrower than the view, the box is in the middle.
function panInsideBox(oldPan, newPan) {
    if (panZoom === null) {
        return newPan;
    }
    var sizes = panZoom.getSizes();
    var pixelsPerMetre = currentPixelsPerMetre();
    var viewWidthMetres = sizes.width / pixelsPerMetre;
    var viewHeightMetres = sizes.height / pixelsPerMetre;

    var leftMetres = xMin - newPan.x / pixelsPerMetre;
    if (viewWidthMetres >= boxRight - boxLeft) {
        leftMetres = (boxLeft + boxRight) / 2 - viewWidthMetres / 2;
    } else {
        leftMetres = Math.min(Math.max(leftMetres, boxLeft), boxRight - viewWidthMetres);
    }
    var topMetres = yMax + newPan.y / pixelsPerMetre;
    if (viewHeightMetres >= boxTop - boxBottom) {
        topMetres = (boxBottom + boxTop) / 2 + viewHeightMetres / 2;
    } else {
        topMetres = Math.max(Math.min(topMetres, boxTop), boxBottom + viewHeightMetres);
    }
    return { x: (xMin - leftMetres) * pixelsPerMetre, y: (topMetres - yMax) * pixelsPerMetre };
}

// The ego car in the middle, START_VIEW_METRES on the shorter side.
// Without an ego position, or if the whole drive is smaller: the whole drive.
function showStartView() {
    panZoom.fit();
    panZoom.center();
    if (!hasEgo) {
        return;
    }
    var sizes = panZoom.getSizes();
    var wantedPixelsPerMetre = Math.min(sizes.width, sizes.height) / START_VIEW_METRES;
    if (wantedPixelsPerMetre <= currentPixelsPerMetre()) {
        return;
    }
    panZoom.zoomBy(wantedPixelsPerMetre / currentPixelsPerMetre());
    centreOnEgo();
}

// The ego car in the middle, the zoom stays.
function centreOnEgo() {
    if (!hasEgo) {
        return;
    }
    var sizes = panZoom.getSizes();
    var pixelsPerMetre = currentPixelsPerMetre();
    panZoom.pan({ x: sizes.width / 2 - (egoX - xMin) * pixelsPerMetre,
                  y: sizes.height / 2 - (yMax - egoY) * pixelsPerMetre });
}

function drawAxes() {
    var pan = panZoom.getPan();
    var sizes = panZoom.getSizes();
    var pixelsPerMetre = currentPixelsPerMetre();
    var leftMetres = xMin - pan.x / pixelsPerMetre;
    var rightMetres = xMin + (sizes.width - pan.x) / pixelsPerMetre;
    var topMetres = yMax + pan.y / pixelsPerMetre;
    var bottomMetres = yMax - (sizes.height - pan.y) / pixelsPerMetre;
    var step = tickStep(PIXELS_BETWEEN_TICKS / pixelsPerMetre);

    // the axes and the grid are not exactly where the map is: shift by the difference
    var mapBox = map.getBoundingClientRect();
    var xAxisBox = xAxis.getBoundingClientRect();
    var yAxisBox = yAxis.getBoundingClientRect();
    var gridBox = grid.getBoundingClientRect();
    xAxis.replaceChildren();
    yAxis.replaceChildren();
    grid.replaceChildren();

    var xValues = tickValues(leftMetres, rightMetres, step);
    for (var i = 0; i < xValues.length; i++) {
        var x = pan.x + (xValues[i] - xMin) * pixelsPerMetre;
        var xOnAxis = x + mapBox.left - xAxisBox.left;
        var xOnGrid = x + mapBox.left - gridBox.left;
        addLine(xAxis, "tick-line", xOnAxis, 0, xOnAxis, TICK_LENGTH);
        addText(xAxis, xOnAxis, TICK_LENGTH + 8, "middle", tickText(xValues[i], step));
        addLine(grid, "grid-line", xOnGrid, 0, xOnGrid, gridBox.height);
    }
    var yValues = tickValues(bottomMetres, topMetres, step);
    var yAxisWidth = yAxisBox.width;
    for (var j = 0; j < yValues.length; j++) {
        var y = pan.y + (yMax - yValues[j]) * pixelsPerMetre;
        var yOnAxis = y + mapBox.top - yAxisBox.top;
        var yOnGrid = y + mapBox.top - gridBox.top;
        addLine(yAxis, "tick-line", yAxisWidth - TICK_LENGTH, yOnAxis, yAxisWidth, yOnAxis);
        addText(yAxis, yAxisWidth - TICK_LENGTH - 3, yOnAxis, "end", tickText(yValues[j], step));
        addLine(grid, "grid-line", 0, yOnGrid, gridBox.width, yOnGrid);
    }
}

panZoom = svgPanZoom(map, {
    controlIconsEnabled: true,
    fit: true,
    center: true,
    minZoom: 1,
    maxZoom: 200,
    zoomScaleSensitivity: 0.3,
    beforePan: panInsideBox,
    onZoom: keepMarkSizes,
    onUpdatedCTM: function () {
        if (panZoom !== null) {
            drawAxes();
        }
    }
});
setZoomLimit();
showStartView();
keepMarkSizes();
drawAxes();

window.addEventListener("resize", function () {
    panZoom.resize();
    setZoomLimit();
    showStartView();
    keepMarkSizes();
    drawAxes();
});

// "drive": the whole drive, the view stays. A frame: the cars at the frame with the predictions, the view moves
// to its ego car.
function showSelectedMode() {
    if (modeSelect.value === "drive") {
        mapPage.dataset.mode = "drive";
    } else {
        mapPage.dataset.mode = "frame";
        mapPage.dataset.frame = modeSelect.value;
    }
}

if (modeSelect !== null) {
    showSelectedMode();  // after a reload Firefox keeps the selected entry
    modeSelect.addEventListener("change", function () {
        closeCarInfo();  // the boxes of another mode or frame have other ids
        showSelectedMode();
        if (modeSelect.value !== "drive") {
            setEgo(modeSelect.options[modeSelect.selectedIndex]);
            centreOnEgo();
        }
        showEgoInfo();
    });
}

// The predictions of one predictor in frame mode. The view stays where it is.
var predictorSelect = document.querySelector(".predictor-select select");

if (predictorSelect !== null) {
    mapPage.dataset.predictor = predictorSelect.value;  // after a reload Firefox keeps the selected method
    predictorSelect.addEventListener("change", function () {
        mapPage.dataset.predictor = predictorSelect.value;
    });
}

// Info panel. Each car box is a group with the id car_drive_<key> or car_frame_<frame>_<key>, key "ego" or the track id.
// Its info is a hidden block: car_info_<frame>_<key> for the ego car and the moving cars at a frame,
// car_info_<key> for a parked car. Press and release on the same spot is a click, else a drag.
// Pointer events, not click: svg-pan-zoom calls preventDefault on touchstart, so a touch gives no click.
var carPanel = document.querySelector(".car-panel");
var carInfoBlocks = carPanel.querySelectorAll(".car-info");
var closeButtons = carPanel.querySelectorAll(".car-close");
var tapHint = document.querySelector(".tap-hint");  // removed at the first click on a car
var narrowScreen = window.matchMedia("(max-width: 700px)");  // as in style.css: the panel lies over the map
var selectedBox = null;
var pressX = 0;
var pressY = 0;

function closeCarInfo() {
    for (var i = 0; i < carInfoBlocks.length; i++) {
        carInfoBlocks[i].hidden = true;
    }
    carPanel.classList.remove("open");
    if (selectedBox !== null) {
        selectedBox.classList.remove("selected");
        selectedBox = null;
    }
}

function showCarInfo(box) {
    closeCarInfo();
    var parts = box.id.split("_");
    var block = null;
    if (parts[1] === "drive") {
        block = document.getElementById("car_info_" + parts[2]);
    } else {
        block = document.getElementById("car_info_" + parts[2] + "_" + parts[3]);
        if (block === null) {
            block = document.getElementById("car_info_" + parts[3]);  // a parked car
        }
    }
    if (block === null) {
        return;
    }
    block.hidden = false;
    carPanel.classList.add("open");
    carPanel.scrollTop = 0;
    box.classList.add("selected");
    selectedBox = box;
}

// The info of the ego car at the selected frame. Only on wide screens: on narrow ones the panel hides half the map.
// Nothing in drive mode or without an ego car at the frame.
function showEgoInfo() {
    if (narrowScreen.matches || modeSelect === null || modeSelect.value === "drive") {
        return;
    }
    var box = document.getElementById("car_frame_" + modeSelect.value + "_ego");
    if (box !== null) {
        showCarInfo(box);
    }
}

map.addEventListener("pointerdown", function (event) {
    pressX = event.clientX;
    pressY = event.clientY;
});

map.addEventListener("pointerup", function (event) {
    if (event.button !== 0) {
        return;
    }
    if (Math.hypot(event.clientX - pressX, event.clientY - pressY) > CLICK_MOVE_PIXELS) {
        return;
    }
    if (event.target.closest("#svg-pan-zoom-controls") !== null) {
        return;
    }
    var box = event.target.closest('g[id^="car_"]');
    if (box === null) {
        closeCarInfo();  // a click on the empty map
    } else {
        showCarInfo(box);
        if (tapHint !== null) {
            tapHint.remove();
            tapHint = null;
        }
    }
});

for (var c = 0; c < closeButtons.length; c++) {
    closeButtons[c].addEventListener("click", closeCarInfo);
}

document.addEventListener("keydown", function (event) {
    if (event.key === "Escape") {
        closeCarInfo();
    }
});

showEgoInfo();
