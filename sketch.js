let classifier;
let imageModelURL = "https://teachablemachine.withgoogle.com/models/QUCdrFJbJ/"
let video;
let textLabel = "Wait please"
let helpText = "Make sure your lighting is good, and make sure your food is close to the camera"
let confidenceThreshold = 0.97;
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
}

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
    // The user tapped while we were loading: cut out now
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
    drawingContext.drawImage(cutout, 0, 0, width, height) // cut-out food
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
  if (snapshot && !cutout) {
    if (cutState === "waiting") {
      dimScreen();
      drawSpinner("Getting the cutout tool ready…");
    } else if (cutState === "cutting") {
      dimScreen();
      drawSpinner("Cutting out…");
    } else {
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

function handleCanvasTap() {
  if (!snapshot || cutout || cutState !== "idle" || segmenterFailed) return;

  // Tap position as 0–1, which is what the segmenter expects
  let tap = { x: constrain(mouseX / width, 0, 1), y: constrain(mouseY / height, 0, 1) };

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
      segmenter.segment(shot, { keypoint: tap }, (result) => {
        cutout = makeCutout(shot, result.categoryMask, tap);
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

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let i = (y * w + x) * 4;
      if (!isObject(x, y)) {
        px[i + 3] = 0; // background: make transparent
      } else if (isNearEdge(x, y, outlineWidth, isObject)) {
        px[i] = 255; px[i + 1] = 255; px[i + 2] = 255; // outline: white
      }
    }
  }

  ctx.putImageData(img, 0, 0);
  return out;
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
