// Imports
const path = require("path");
const ort = require("onnxruntime-node");
const { preprocessImage } = require("./preprocess");
const {
    decodePredictions,
    applyNMS
} = require("./postprocess");

// Registry of model paths for different fruit types
const modelPaths = {
    durian: path.join(__dirname, "models", "durian.onnx"),
    lemon: path.join(__dirname, "models", "lemon.onnx"),
    rambutan: path.join(__dirname, "models", "rambutan.onnx")
};

const modelSessions = {};

async function loadModel(modelName) {

    if (!modelPaths[modelName]) {
        throw new Error("Invalid model selection.");
    }

    if (!modelSessions[modelName]) {

        console.log(`Loading ${modelName} model...`);

        modelSessions[modelName] =
            await ort.InferenceSession.create(modelPaths[modelName]);

        console.log(`${modelName} model loaded successfully.`);
    }

    return modelSessions[modelName];
}

async function runDetection(imageBuffer, modelName, confidenceThreshold) {

    // 1. Preprocess the image only once.
    const processed = await preprocessImage(imageBuffer);

    // 2. Determine which models should run.
    let selectedModels;

    if (modelName === "combined") {
        selectedModels = Object.keys(modelPaths);
    } else if (modelPaths[modelName]) {
        selectedModels = [modelName];
    } else {
        throw new Error("Invalid model selection.");
    }

    // 3. Store detections from all selected models.
    let allDetections = [];

    let totalInferenceTimeMs = 0;

    // 4. Run each selected model.
    for (const name of selectedModels) {

        const session = await loadModel(name);

        const inputName = session.inputNames[0];
        const outputName = session.outputNames[0];

        // Measure actual ONNX model inference time.
        const inferenceStart = performance.now();

        const results = await session.run({
            [inputName]: processed.tensor
        });

        const inferenceEnd = performance.now();

        totalInferenceTimeMs += inferenceEnd - inferenceStart;

        // 5. Decode predictions.
        const detections = decodePredictions(
            results[outputName],
            confidenceThreshold,
            processed
        );

        // Assign each model to its designated fruit class.
        const targetClassIds = {
            durian: 0,
            lemon: 1,
            rambutan: 2
        };

        // Keep only the class assigned to the current model.
        const selectedClassId = targetClassIds[name];

        const filteredDetections = detections.filter(
            detection => detection.classId === selectedClassId
        );

        // 6. Merge predictions.
        allDetections.push(...filteredDetections);
    }

    // 7. Apply NMS after merging all model predictions.
    const filteredDetections = applyNMS(allDetections, 0.45);

    // 8. Return final results.
    return {
        detections: filteredDetections,
        objectCount: filteredDetections.length,
        imageWidth: processed.originalWidth,
        imageHeight: processed.originalHeight,
        modelsUsed: selectedModels,
        inferenceTimeMs: totalInferenceTimeMs
    };
}

module.exports = {
    runDetection
};