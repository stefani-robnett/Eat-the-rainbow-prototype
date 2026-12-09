let classifier;
let imageModelURL = "https://teachablemachine.withgoogle.com/models/QUCdrFJbJ/"
let video;
let textLabel = "Wait please"
let helpText = "Make sure your lighting is good, and make sure your food is close to the camera"
let confidenceThreshold = 0.95;
let captureButton;

// MediaPipe Interactive Segmenter (tap-to-cut-out). Pinned to 0.10.x:
// version 1.x changed this API and needs a different model.
const MEDIAPIPE_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35";
const SEGMENTER_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/interactive_segmenter/magic_touch/float32/1/magic_touch.tflite";
let segmenter = null;
let segmenterFailed = false;

// Loading state
let classifierReady = false;
let loadError = null;

// Capture state
let snapshot = null;   // canvas holding the captured frame
let cutout = null;     // canvas holding the cut-out food with its outline
let cutState = "idle"; // "idle" | "waiting" (tool still loading) | "cutting"
let pendingTap = null; // tap saved while the cutout tool was still loading
let tapMessage = "Tap the food to cut it out";

// Automatic cutout: after Capture we "tap" the center of the photo for the user.
// If the result is too small or too big to be the food, we ask the user to tap instead.
const AUTO_MIN_COVERAGE = 0.03; // cutout must cover at least 3% of the photo…
const AUTO_MAX_COVERAGE = 0.8;  // …and at most 80%

// Health info from the JSON files in Data/
let produceData = null; // produce.json: one object per food
let healthData = null;  // health-properties-attributes.json: one object per property
let healthRows = null;  // [{ property, amount, attribute }] for the captured food
let healthLoadError = null; // set if the JSON files couldn't be loaded

// Model labels whose name is different in produce.json
const LABEL_TO_PRODUCE = {
  "Garlic": "Garlic Bulb",
  "Carrots": "Orange Baby Carrot"
};

function setup() {
  let cnv = createCanvas(393, 600);
  cnv.mousePressed(handleCanvasTap); // taps on the canvas only, not the button

  video = createCapture(VIDEO, { flipped: false });
  video.size(393, 600);
  video.hide();

  captureButton = createButton("Capture");
  captureButton.position(width / 2 - 60, height - 70);
  captureButton.size(120, 50);
  captureButton.mousePressed(toggleCapture);
  captureButton.attribute("disabled", ""); // enabled once a food is recognized
  captureButton.hide();                    // shown once the food model loads

  // Start both downloads in the background so draw() can show a loading screen
  loadClassifier();
  loadSegmenter();
  // loadHealthData(); // JSON nutrient data (disabled)
}

/* JSON nutrient data (disabled)
async function loadHealthData() {
  try {
    produceData = await loadJSON("Data/produce.json");
    healthData = await loadJSON("Data/health-properties-attributes.json");
    // Food was captured before the data finished loading: look it up now
    if (snapshot && !healthRows) healthRows = getHealthRows(textLabel);
  } catch (err) {
    console.error("Couldn't load health data", err);
    healthLoadError = location.protocol === "file:"
      ? "Couldn't load health info: open the page through a local server, not as a file"
      : "Couldn't load health info (check the files in Data/)";
  }
}
*/

async function loadClassifier() {
  try {
    classifier = await ml5.imageClassifier(imageModelURL + "model.json", {
      flipped: true});
    classifierReady = true;
    captureButton.show();
    classifier.classifyStart(video, handleResult);
  } catch (err) {
    console.error(err);
    loadError = "Couldn't load the food model. Check your connection and refresh.";
  }
}

async function loadSegmenter() {
  try {
    const vision = await import(MEDIAPIPE_URL + "/vision_bundle.mjs");
    const fileset = await vision.FilesetResolver.forVisionTasks(MEDIAPIPE_URL + "/wasm");
    segmenter = await vision.InteractiveSegmenter.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: SEGMENTER_MODEL_URL, delegate: "CPU" },
      outputCategoryMask: true,
      outputConfidenceMasks: false
    });
    // A cutout was requested while we were loading: run it now
    if (pendingTap && snapshot) runCutout(pendingTap);
  } catch (err) {
    console.error(err);
    segmenterFailed = true;
    pendingTap = null;
    cutState = "idle";
    tapMessage = "The cutout tool couldn't load. Check your connection and refresh.";
  }
}

function draw() {
  if (loadError) {
    background(30);
    drawCenteredMessage(loadError);
    return;
  }
  if (!classifierReady) {
    background(30);
    drawSpinner("Loading…");
    return;
  }

  if (cutout) {
    background(40);
    drawSmallCutout();   // cut-out food at half size
    // drawHealthTable();   // first 3 health properties (JSON nutrient data, disabled)
  } else if (snapshot) {
    drawingContext.drawImage(snapshot, 0, 0, width, height) // frozen snapshot
  } else {
    image(video, 0, 0, width, height)                     // live camera
  }

  textAlign(LEFT)
  textSize(32)
  fill(255)
  stroke(0)
  strokeWeight(2)
  text(textLabel, 10, 10, width - 20) // box width so long text wraps

  // Status over the captured photo
  if (snapshot) {
    if (cutState === "waiting") {
      dimScreen();
      drawSpinner("Getting the cutout tool ready…");
    } else if (cutState === "cutting") {
      dimScreen();
      drawSpinner("Cutting out…");
    } else if (!cutout) {
      drawHint(tapMessage);
    }
  }
}

function handleResult(results){
  if (snapshot) return; // captured, ignore late results

  let top = results[0];

  if (top.confidence >= confidenceThreshold) {
    textLabel = top.label;
    captureButton.removeAttribute("disabled");
  } else {
    textLabel = helpText
    captureButton.attribute("disabled", "");
  }
}

// Capture freezes the frame and label; Retake goes back to the live camera
function toggleCapture() {
  if (snapshot) {
    snapshot = null;
    cutout = null;
    healthRows = null;
    cutState = "idle";
    pendingTap = null;
    textLabel = "Wait please";
    captureButton.html("Capture");
    captureButton.attribute("disabled", "");
    classifier.classifyStart(video, handleResult);
  } else {
    snapshot = grabFrame();
    captureButton.html("Retake");
    classifier.classifyStop();
    // healthRows = getHealthRows(textLabel); // JSON nutrient data (disabled)
    tapMessage = segmenterFailed
      ? "The cutout tool couldn't load. Check your connection and refresh."
      : "Tap the food to cut it out";
    startCutout({ x: 0.5, y: 0.5, auto: true }); // automatic: center of the photo
  }
}

// Copy the current camera frame into its own canvas at full camera resolution
function grabFrame() {
  let c = document.createElement("canvas");
  c.width = video.elt.videoWidth || width;
  c.height = video.elt.videoHeight || height;
  c.getContext("2d").drawImage(video.elt, 0, 0, c.width, c.height);
  return c;
}

// A tap on the photo cuts out what was tapped
function handleCanvasTap() {
  if (!snapshot || cutout || cutState !== "idle" || segmenterFailed) return;

  // Tap position as 0–1, which is what the segmenter expects
  startCutout({ x: constrain(mouseX / width, 0, 1), y: constrain(mouseY / height, 0, 1), auto: false });
}

function startCutout(tap) {
  if (segmenterFailed) return;
  if (!segmenter) {
    pendingTap = tap; // runs automatically when loading finishes
    cutState = "waiting";
  } else {
    runCutout(tap);
  }
}

function runCutout(tap) {
  cutState = "cutting";
  pendingTap = null;
  let shot = snapshot;

  // Wait a moment so the "Cutting out…" screen draws before the work starts
  setTimeout(() => {
    if (snapshot !== shot) return; // user pressed Retake meanwhile
    try {
      segmenter.segment(shot, { keypoint: { x: tap.x, y: tap.y } }, (result) => {
        let made = makeCutout(shot, result.categoryMask, tap);
        let tooSmallOrBig = made.coverage < AUTO_MIN_COVERAGE || made.coverage > AUTO_MAX_COVERAGE;
        if (tap.auto && tooSmallOrBig) {
          // The center probably missed the food: let the user tap it instead
          cutout = null;
          tapMessage = "Couldn't find the food automatically. Tap the food to cut it out.";
        } else {
          cutout = made;
        }
      });
    } catch (err) {
      console.error(err);
      tapMessage = "Couldn't cut that out. Try tapping again.";
    }
    cutState = "idle";
  }, 50);
}

// Keep only the tapped object's pixels and draw a bright outline around it
function makeCutout(shot, mask, tap) {
  let w = mask.width;
  let h = mask.height;
  let maskData = mask.getAsUint8Array();

  // Whatever value the mask has under the tap is "the object"
  let objectValue = maskData[floor(tap.y * (h - 1)) * w + floor(tap.x * (w - 1))];
  let isObject = (x, y) =>
    x >= 0 && y >= 0 && x < w && y < h && maskData[y * w + x] === objectValue;

  let out = document.createElement("canvas");
  out.width = w;
  out.height = h;
  let ctx = out.getContext("2d");
  ctx.drawImage(shot, 0, 0, w, h);
  let img = ctx.getImageData(0, 0, w, h);
  let px = img.data;

  let outlineWidth = max(2, round(w / 150)); // scales with camera resolution
  let objectPixels = 0;
  let minX = w, minY = h, maxX = 0, maxY = 0; // box around the food

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let i = (y * w + x) * 4;
      if (!isObject(x, y)) {
        px[i + 3] = 0; // background: make transparent
        continue;
      }
      objectPixels++;
      minX = min(minX, x); maxX = max(maxX, x);
      minY = min(minY, y); maxY = max(maxY, y);
      if (isNearEdge(x, y, outlineWidth, isObject)) {
        px[i] = 255; px[i + 1] = 255; px[i + 2] = 255; // outline: white
      }
    }
  }

  ctx.putImageData(img, 0, 0);
  // coverage = how much of the photo the cutout fills (0–1)
  return {
    canvas: out, w, h,
    minX, minY, maxX, maxY,
    coverage: objectPixels / (w * h)
  };
}

// ---- Result screen: smaller cutout + health table ----

const CUTOUT_SCALE = 0.5;  // food drawn at 50% of its size in the photo
const CUTOUT_TOP = 60;     // space between the label and the table
const CUTOUT_BOTTOM = 300;
const TABLE_TOP = 310;

function drawSmallCutout() {
  let c = cutout;
  let boxW = c.maxX - c.minX + 1;
  let boxH = c.maxY - c.minY + 1;

  // Size the food had on screen, then halve it
  let drawW = boxW * (width / c.w) * CUTOUT_SCALE;
  let drawH = boxH * (height / c.h) * CUTOUT_SCALE;

  // Shrink further only if it still doesn't fit its area
  let areaW = width - 20;
  let areaH = CUTOUT_BOTTOM - CUTOUT_TOP;
  let fit = min(1, areaW / drawW, areaH / drawH);
  drawW *= fit;
  drawH *= fit;

  let x = (width - drawW) / 2;
  let y = CUTOUT_TOP + (areaH - drawH) / 2;
  drawingContext.drawImage(c.canvas, c.minX, c.minY, boxW, boxH, x, y, drawW, drawH);
}

/* JSON nutrient data (disabled)
// Look up the first 3 health properties for a model label
function getHealthRows(label) {
  if (!produceData || !healthData) return null;

  // Find the food (ignoring capitalization, e.g. "broccolini" vs "Broccolini")
  let name = (LABEL_TO_PRODUCE[label] || label).toLowerCase();
  let food = produceData.find((item) => item["Produce"].trim().toLowerCase() === name);
  if (!food) return null;

  let keys = ["Health property", "Health property 1", "Health property 2"];
  let rows = [];
  for (let key of keys) {
    let property = String(food[key] ?? "").trim();
    if (!property) continue;
    let amount = String(food[key + " quantity"] ?? "").trim();

    // Find what this property does
    let match = healthData.find(
      (item) => item["Health property"].trim().toLowerCase() === property.toLowerCase()
    );
    let attribute = match ? match["Attribute"] : "";
    rows.push({ property, amount, attribute });
  }
  return rows;
}
*/

function drawHealthTable() {
  let x = 10;
  let w = width - 20;
  let pad = 8;
  let leftW = 120;                  // "Health property" column
  let rightW = w - leftW - pad * 3; // "Health attributes" column
  let lineH = 16;

  push();
  textAlign(LEFT, TOP);
  noStroke();

  if (!healthRows || healthRows.length === 0) {
    let message = "No health info for \"" + textLabel + "\" yet";
    if (healthLoadError) message = healthLoadError;
    else if (!produceData || !healthData) message = "Loading health info…";

    fill(255, 235);
    rect(x, TABLE_TOP, w, 56, 10);
    fill(40);
    textSize(14);
    text(message, x + pad, TABLE_TOP + 10, w - pad * 2);
    pop();
    return;
  }

  // Work out each row's height from how many lines its text wraps to
  let layout = healthRows.map((row) => {
    textSize(14);
    textStyle(BOLD);
    let nameLines = wrapLines(row.property, leftW);
    textSize(13);
    textStyle(NORMAL);
    let attrLines = wrapLines(row.attribute || "—", rightW);
    let leftCount = nameLines.length + (row.amount ? 1 : 0);
    return { row, nameLines, attrLines, h: max(leftCount, attrLines.length) * lineH + pad * 2 };
  });
  let headerH = 26;
  let totalH = headerH + layout.reduce((sum, l) => sum + l.h, 0);

  // Background card
  fill(255, 235);
  rect(x, TABLE_TOP, w, totalH, 10);

  // Header
  fill(40);
  textSize(13);
  textStyle(BOLD);
  text("Property", x + pad, TABLE_TOP + 7);
  text("Helps with...", x + pad * 2 + leftW, TABLE_TOP + 7);

  // Rows
  let y = TABLE_TOP + headerH;
  for (let l of layout) {
    stroke(200);
    strokeWeight(1);
    line(x + pad, y, x + w - pad, y);
    noStroke();

    let ty = y + pad;
    fill(40);
    textSize(14);
    textStyle(BOLD);
    for (let s of l.nameLines) { text(s, x + pad, ty); ty += lineH; }
    if (l.row.amount) {
      fill(110);
      textSize(12);
      textStyle(NORMAL);
      text(l.row.amount, x + pad, ty);
    }

    fill(40);
    textSize(13);
    textStyle(NORMAL);
    let ay = y + pad;
    for (let s of l.attrLines) { text(s, x + pad * 2 + leftW, ay); ay += lineH; }

    y += l.h;
  }
  pop();
}

// Split text into lines that fit maxW at the current text size
function wrapLines(str, maxW) {
  let words = str.split(" ");
  let lines = [];
  let line = "";
  for (let word of words) {
    let attempt = line ? line + " " + word : word;
    if (line && textWidth(attempt) > maxW) {
      lines.push(line);
      line = word;
    } else {
      line = attempt;
    }
  }
  if (line) lines.push(line);
  return lines;
}

function isNearEdge(x, y, distance, isObject) {
  for (let d = 1; d <= distance; d++) {
    if (!isObject(x + d, y) || !isObject(x - d, y) ||
        !isObject(x, y + d) || !isObject(x, y - d)) {
      return true;
    }
  }
  return false;
}

// ---- Drawing helpers ----

function drawSpinner(message) {
  push();
  translate(width / 2, height / 2 - 30);
  rotate(frameCount * 0.1);
  noFill();
  stroke(255);
  strokeWeight(6);
  arc(0, 0, 60, 60, 0, PI * 1.5);
  pop();
  drawCenteredMessage(message, height / 2 + 20);
}

function drawCenteredMessage(message, y = height / 2 - 40) {
  push();
  textAlign(CENTER, TOP);
  textSize(22);
  fill(255);
  noStroke();
  text(message, 20, y, width - 40);
  pop();
}

function drawHint(message) {
  push();
  textAlign(CENTER, BOTTOM);
  textSize(20);
  fill(255);
  stroke(0);
  strokeWeight(3);
  text(message, 20, height - 140, width - 40, 60);
  pop();
}

function dimScreen() {
  push();
  noStroke();
  fill(0, 150);
  rect(0, 0, width, height);
  pop();
}
