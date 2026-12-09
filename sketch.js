let classifier;
let imageModelURL = "https://teachablemachine.withgoogle.com/models/QUCdrFJbJ/"
let video; 
let textLabel = "Wait please"
let helpText = "Make sure your lighting is good, and make sure your food is close to the camera"
let confidenceThreshold = 0.97; 

async function setup() {
  createCanvas(393, 600);
  classifier = await ml5.imageClassifier(imageModelURL + "model.json", {
    flipped: true});

  video = createCapture(VIDEO, { flipped: false });
  video.size(393, 600);
  video.hide();

  classifier.classifyStart(video, handleResult);
}

function draw() {
  image(video, 0,0, width, height)
  textSize(32)
  fill(255)
  stroke(0)
  strokeWeight(2)
  text(textLabel, 10, 30)
}

function handleResult(results){
  let top = results[0];

  if (top.confidence >= confidenceThreshold) {
    console.log(results)
    textLabel = top.label;
  } else {
    textLabel = helpText
  }
  // console.log(results)
  // textLabel = results[0].label
}