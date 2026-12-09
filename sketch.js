let classifier;
let imageModelURL = "https://teachablemachine.withgoogle.com/models/QUCdrFJbJ/"
let video;
let textLabel = "Wait please"
let helpText = "Make sure your lighting is good, and make sure your food is close to the camera"
let confidenceThreshold = 0.97;
let capturedImage = null; // stays null until the user captures
let captureButton;

async function setup() {
  createCanvas(393, 600);
  classifier = await ml5.imageClassifier(imageModelURL + "model.json", {
    flipped: true});

  video = createCapture(VIDEO, { flipped: false });
  video.size(393, 600);
  video.hide();

  captureButton = createButton("Capture");
  captureButton.position(width / 2 - 60, height - 70);
  captureButton.size(120, 50);
  captureButton.mousePressed(toggleCapture);
  captureButton.attribute("disabled", ""); // enabled once a food is recognized

  classifier.classifyStart(video, handleResult);
}

function draw() {
  if (capturedImage) {
    image(capturedImage, 0, 0, width, height) // frozen snapshot
  } else {
    image(video, 0, 0, width, height)         // live camera
  }
  textSize(32)
  fill(255)
  stroke(0)
  strokeWeight(2)
  text(textLabel, 10, 10, width - 20) // box width so long text wraps
}

function handleResult(results){
  if (capturedImage) return; // captured, ignore late results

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
  if (capturedImage) {
    capturedImage = null;
    textLabel = "Wait please";
    captureButton.html("Capture");
    captureButton.attribute("disabled", "");
    classifier.classifyStart(video, handleResult);
  } else {
    capturedImage = video.get(); // snapshot of the current frame
    captureButton.html("Retake");
    classifier.classifyStop();
  }
}
