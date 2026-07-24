// --- 1. SETUP MAIN CANVAS ---
const canvas = document.getElementById('nnCanvas');
const ctx = canvas.getContext('2d');
const container = document.getElementById('canvas-container');

function resizeCanvas() {
    canvas.width = container.clientWidth;
    canvas.height = container.clientHeight;
    updateArchitecture();
}
window.addEventListener('resize', resizeCanvas);

// --- 2. ARCHITECTURE VISUALIZATION ---
function getArchitecture() {
    const inputVal = document.getElementById('layerSizes').value;
    const hidden = inputVal.split(',').map(n => parseInt(n.trim())).filter(n => !isNaN(n) && n > 0);
    return [784, ...hidden, 10];
}

function drawNetwork() {
    const arch = getArchitecture();
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const maxNodesToDraw = 10;
    const layerWidth = canvas.width / (arch.length + 1);

    const layerNodes = arch.map((size, layerIndex) => {
        const nodesToDraw = Math.min(size, maxNodesToDraw);
        const x = layerWidth * (layerIndex + 1);
        const spacing = Math.min(40, canvas.height / (nodesToDraw + 2));
        const startY = (canvas.height - (nodesToDraw - 1) * spacing) / 2;

        const nodes = [];
        for (let i = 0; i < nodesToDraw; i++) {
            nodes.push({ x: x, y: startY + i * spacing });
        }
        return nodes;
    });

    ctx.strokeStyle = "rgba(255, 255, 255, 0.05)";
    ctx.lineWidth = 1;
    for (let i = 0; i < layerNodes.length - 1; i++) {
        layerNodes[i].forEach(nodeA => {
            layerNodes[i + 1].forEach(nodeB => {
                ctx.beginPath();
                ctx.moveTo(nodeA.x, nodeA.y);
                ctx.lineTo(nodeB.x, nodeB.y);
                ctx.stroke();
            });
        });
    }

    layerNodes.forEach(layer => {
        layer.forEach(node => {
            ctx.beginPath();
            ctx.arc(node.x, node.y, 6, 0, Math.PI * 2);
            ctx.fillStyle = "#4CAF50";
            ctx.fill();
            ctx.strokeStyle = "#121212";
            ctx.lineWidth = 2;
            ctx.stroke();
        });
    });

    ctx.fillStyle = "#aaa";
    ctx.font = "14px Arial";
    ctx.textAlign = "center";
    arch.forEach((size, i) => {
        const x = layerWidth * (i + 1);
        ctx.fillText(`Layer: ${size}`, x, canvas.height - 20);
    });
}

function updateArchitecture() { drawNetwork(); }

// --- 3. CHART.JS SETUP ---
const plotCtx = document.getElementById('plotCanvas').getContext('2d');
let accuracyChart = new Chart(plotCtx, {
    type: 'line',
    data: { labels: [], datasets: [{ label: 'Accuracy', data: [], borderColor: '#4CAF50', tension: 0.1 }] },
    options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 1 } } }
});

// --- 4. TF.JS MODEL & TRAINING ---
let currentModel = null;
let layerWeightsData = [];
let weightShapes = [];

async function trainModel() {
    const btn = document.getElementById('trainBtn');
    btn.disabled = true;
    btn.innerText = "Training...";

    accuracyChart.data.labels = [];
    accuracyChart.data.datasets[0].data = [];
    accuracyChart.update();

    const wCanvas = document.getElementById('weightCanvas');
    wCanvas.getContext('2d').clearRect(0, 0, wCanvas.width, wCanvas.height);
    document.getElementById('layerSelect').disabled = true;

    const arch = getArchitecture();
    const hidden = arch.slice(1, -1);

    currentModel = tf.sequential();

    if (hidden.length > 0) {
        currentModel.add(tf.layers.dense({ units: hidden[0], inputShape: [784], activation: 'relu' }));
        for (let i = 1; i < hidden.length; i++) {
            currentModel.add(tf.layers.dense({ units: hidden[i], activation: 'relu' }));
        }
        currentModel.add(tf.layers.dense({ units: 10, activation: 'softmax' }));
    } else {
        currentModel.add(tf.layers.dense({ units: 10, inputShape: [784], activation: 'softmax' }));
    }

    currentModel.compile({
        optimizer: tf.train.adam(0.01),
        loss: 'categoricalCrossentropy',
        metrics: ['accuracy']
    });

    const xs = tf.randomNormal([500, 784]);
    const ys = tf.oneHot(tf.randomUniform([500], 0, 10, 'int32'), 10);

    await currentModel.fit(xs, ys, {
        epochs: 20,
        batchSize: 32,
        callbacks: {
            onEpochEnd: (epoch, logs) => {
                accuracyChart.data.labels.push(`Ep ${epoch + 1}`);
                accuracyChart.data.datasets[0].data.push(logs.acc);
                accuracyChart.update();
            }
        }
    });

    btn.disabled = false;
    btn.innerText = "Train Model (Synthetic Data)";

    xs.dispose();
    ys.dispose();

    await processWeights();
}

// --- 5. WEIGHT VISUALIZATION ---
async function processWeights() {
    const select = document.getElementById('layerSelect');
    select.innerHTML = '';
    layerWeightsData = [];
    weightShapes = [];

    for (let i = 0; i < currentModel.layers.length; i++) {
        const weightsTensor = currentModel.layers[i].getWeights()[0];
        if (weightsTensor) {
            const shape = weightsTensor.shape;
            const data = await weightsTensor.data();

            layerWeightsData.push(data);
            weightShapes.push(shape);

            const option = document.createElement('option');
            option.value = layerWeightsData.length - 1;
            option.text = `Dense Layer ${i + 1} (${shape[0]} × ${shape[1]})`;
            select.appendChild(option);
        }
    }

    select.disabled = false;
    drawWeights();
}

function drawWeights() {
    const select = document.getElementById('layerSelect');
    if (select.selectedIndex === -1 || layerWeightsData.length === 0) return;

    const idx = select.value;
    const data = layerWeightsData[idx];
    const [rows, cols] = weightShapes[idx];

    const wCanvas = document.getElementById('weightCanvas');
    wCanvas.width = cols;
    wCanvas.height = rows;

    const wCtx = wCanvas.getContext('2d');
    const imgData = wCtx.createImageData(cols, rows);

    let maxVal = 0;
    for (let i = 0; i < data.length; i++) {
        if (Math.abs(data[i]) > maxVal) maxVal = Math.abs(data[i]);
    }
    if (maxVal === 0) maxVal = 1;

    for (let i = 0; i < data.length; i++) {
        const val = data[i];
        const normalized = Math.abs(val) / maxVal;
        const intensity = Math.floor(normalized * 255);
        const pixelIdx = i * 4;

        if (val > 0) {
            imgData.data[pixelIdx] = 0;
            imgData.data[pixelIdx + 1] = intensity;
            imgData.data[pixelIdx + 2] = 0;
        } else {
            imgData.data[pixelIdx] = intensity;
            imgData.data[pixelIdx + 1] = 0;
            imgData.data[pixelIdx + 2] = 0;
        }
        imgData.data[pixelIdx + 3] = 255;
    }

    wCtx.putImageData(imgData, 0, 0);
}

resizeCanvas();
