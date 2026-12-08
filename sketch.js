let classifier;
let imageModelURL = "https://teachablemachine.withgoogle.com/models/QUCdrFJbJ/"
let video; 
let textLabel = "Wait please"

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
  console.log(results)
  textLabel = results[0].label
}