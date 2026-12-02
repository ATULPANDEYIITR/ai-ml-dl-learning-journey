"use strict";

/*
 * Vanishing and Exploding Gradients in Recurrent Neural Networks.
 *
 * Event-driven gradient monitoring and training stability evaluation.
 * Runtime: Node.js 18+
 * Dependencies: Node.js standard library only.
 */

const fs = require("node:fs/promises");
const { EventEmitter } = require("node:events");

const GradientState = Object.freeze({
    VANISHING: "VANISHING",
    STABLE: "STABLE",
    EXPLODING: "EXPLODING",
    INVALID: "INVALID"
});

class ValidationError extends Error {
    constructor(message) {
        super(message);
        this.name = "ValidationError";
    }
}

class NumericalError extends Error {
    constructor(message) {
        super(message);
        this.name = "NumericalError";
    }
}

function validateNumber(value, name) {
    if (typeof value !== "number" || !Number.isFinite(value)) {
        throw new ValidationError(`${name} must be finite.`);
    }
    return value;
}

function validatePositive(value, name) {
    validateNumber(value, name);

    if (value <= 0) {
        throw new ValidationError(`${name} must be positive.`);
    }
}

function calculateNorm(gradients) {
    if (!Array.isArray(gradients) || gradients.length === 0) {
        throw new ValidationError("Gradient array cannot be empty.");
    }

    // Scaled sum-of-squares avoids unnecessary intermediate overflow.
    let scale = 0;
    let sumSquares = 1;

    for (const gradient of gradients) {
        validateNumber(gradient, "Gradient");

        const absolute = Math.abs(gradient);

        if (absolute === 0) continue;

        if (scale < absolute) {
            sumSquares = 1 + sumSquares * (scale / absolute) ** 2;
            scale = absolute;
        } else {
            sumSquares += (absolute / scale) ** 2;
        }
    }

    return scale === 0 ? 0 : scale * Math.sqrt(sumSquares);
}

class GradientMonitor extends EventEmitter {
    constructor({
        vanishingThreshold = 1e-5,
        explodingThreshold = 10,
        clippingThreshold = 1
    } = {}) {
        super();

        validatePositive(vanishingThreshold, "Vanishing threshold");
        validatePositive(explodingThreshold, "Exploding threshold");
        validatePositive(clippingThreshold, "Clipping threshold");

        if (explodingThreshold <= vanishingThreshold) {
            throw new ValidationError("Invalid gradient thresholds.");
        }

        this.vanishingThreshold = vanishingThreshold;
        this.explodingThreshold = explodingThreshold;
        this.clippingThreshold = clippingThreshold;
        this.history = [];
    }

    evaluate(gradients) {
        const norm = calculateNorm(gradients);

        let state;

        if (norm < this.vanishingThreshold) {
            state = GradientState.VANISHING;
        } else if (norm > this.explodingThreshold) {
            state = GradientState.EXPLODING;
        } else {
            state = GradientState.STABLE;
        }

        const result = Object.freeze({
            norm,
            state,
            timestamp: new Date().toISOString()
        });

        this.history.push(result);

        if (this.history.length > 1000) {
            this.history.shift();
        }

        this.emit("gradient", result);

        if (state !== GradientState.STABLE) {
            this.emit("warning", result);
        }

        return result;
    }

    clip(gradients) {
        const norm = calculateNorm(gradients);

        if (norm <= this.clippingThreshold) {
            return [...gradients];
        }

        const factor = this.clippingThreshold / norm;

        return gradients.map(value => value * factor);
    }

    getStatistics() {
        if (this.history.length === 0) {
            return {
                observations: 0,
                states: {}
            };
        }

        const states = Object.fromEntries(
            Object.values(GradientState).map(
                state => [
                    state,
                    this.history.filter(
                        item => item.state === state
                    ).length
                ]
            )
        );

        return {
            observations: this.history.length,
            states
        };
    }
}

class RecurrentNetwork {
    constructor({
        inputWeight = 0.5,
        recurrentWeight = 0.8,
        bias = 0
    } = {}) {
        this.inputWeight = validateNumber(inputWeight, "Input weight");
        this.recurrentWeight = validateNumber(
            recurrentWeight,
            "Recurrent weight"
        );
        this.bias = validateNumber(bias, "Bias");
        this.steps = [];
    }

    forward(sequence) {
        if (!Array.isArray(sequence) || sequence.length === 0) {
            throw new ValidationError("Sequence must be nonempty.");
        }

        if (sequence.length > 100000) {
            throw new ValidationError("Sequence exceeds maximum length.");
        }

        let state = 0;
        this.steps = [];

        for (const input of sequence) {
            validateNumber(input, "Input");

            const previous = state;
            const z =
                this.inputWeight * input +
                this.recurrentWeight * previous +
                this.bias;

            state = Math.tanh(z);

            this.steps.push({
                input,
                previous,
                state,
                derivative: 1 - state * state
            });
        }

        return state;
    }

    backward(target) {
        validateNumber(target, "Target");

        if (this.steps.length === 0) {
            throw new Error("Forward propagation is required.");
        }

        let delta = this.steps.at(-1).state - target;

        const gradients = {
            inputWeight: 0,
            recurrentWeight: 0,
            bias: 0
        };

        for (let i = this.steps.length - 1; i >= 0; i--) {
            const step = this.steps[i];

            delta *= step.derivative;

            gradients.inputWeight += delta * step.input;
            gradients.recurrentWeight += delta * step.previous;
            gradients.bias += delta;

            delta *= this.recurrentWeight;

            for (const value of Object.values(gradients)) {
                if (!Number.isFinite(value)) {
                    throw new NumericalError(
                        "BPTT produced a non-finite gradient."
                    );
                }
            }
        }

        return gradients;
    }

    applyGradients(gradients, learningRate) {
        validatePositive(learningRate, "Learning rate");

        for (const [name, value] of Object.entries(gradients)) {
            validateNumber(value, name);
        }

        this.inputWeight -= learningRate * gradients.inputWeight;
        this.recurrentWeight -= learningRate * gradients.recurrentWeight;
        this.bias -= learningRate * gradients.bias;

        for (const value of [
            this.inputWeight,
            this.recurrentWeight,
            this.bias
        ]) {
            if (!Number.isFinite(value)) {
                throw new NumericalError(
                    "Parameter update produced invalid weights."
                );
            }
        }
    }
}

class TrainingPipeline extends EventEmitter {
    constructor(network, monitor, learningRate = 0.01) {
        super();

        validatePositive(learningRate, "Learning rate");

        this.network = network;
        this.monitor = monitor;
        this.learningRate = learningRate;
        this.epoch = 0;
    }

    async trainBatch(batch) {
        if (!Array.isArray(batch) || batch.length === 0) {
            throw new ValidationError("Batch cannot be empty.");
        }

        let totalLoss = 0;
        let totalGradients = {
            inputWeight: 0,
            recurrentWeight: 0,
            bias: 0
        };

        for (const example of batch) {
            if (!example || !Array.isArray(example.sequence)) {
                throw new ValidationError("Invalid training example.");
            }

            const prediction = this.network.forward(example.sequence);
            const target = validateNumber(example.target, "Target");

            totalLoss += 0.5 * (prediction - target) ** 2;

            const gradients = this.network.backward(target);

            for (const key of Object.keys(totalGradients)) {
                totalGradients[key] += gradients[key] / batch.length;
            }
        }

        totalLoss /= batch.length;

        const values = Object.values(totalGradients);
        const diagnostic = this.monitor.evaluate(values);
        const clipped = this.monitor.clip(values);

        this.network.applyGradients(
            {
                inputWeight: clipped[0],
                recurrentWeight: clipped[1],
                bias: clipped[2]
            },
            this.learningRate
        );

        this.epoch++;

        const result = Object.freeze({
            epoch: this.epoch,
            loss: totalLoss,
            gradientNorm: diagnostic.norm,
            gradientState: diagnostic.state,
            clipped: diagnostic.norm > this.monitor.clippingThreshold
        });

        this.emit("epoch", result);

        return result;
    }
}

function analyzeSequenceLength(weight, lengths) {
    validateNumber(weight, "Recurrent weight");

    return lengths.map(length => {
        if (!Number.isInteger(length) || length < 0) {
            throw new ValidationError("Invalid sequence length.");
        }

        const exponent = length * Math.log(Math.abs(weight) || 1);

        let magnitude;

        if (weight === 0 && length > 0) {
            magnitude = 0;
        } else if (exponent > Math.log(Number.MAX_VALUE)) {
            magnitude = Infinity;
        } else if (exponent < Math.log(Number.MIN_VALUE)) {
            magnitude = 0;
        } else {
            magnitude = Math.exp(exponent);
        }

        return {
            weight,
            length,
            magnitude,
            state:
                magnitude < 1e-5
                    ? GradientState.VANISHING
                    : magnitude > 10
                        ? GradientState.EXPLODING
                        : GradientState.STABLE
        };
    });
}

async function main() {
    const monitor = new GradientMonitor({
        vanishingThreshold: 1e-5,
        explodingThreshold: 10,
        clippingThreshold: 0.5
    });

    monitor.on("warning", event => {
        console.warn(
            `Gradient warning: ${event.state}, norm=${event.norm}`
        );
    });

    const network = new RecurrentNetwork({
        inputWeight: 0.4,
        recurrentWeight: 0.85
    });

    const pipeline = new TrainingPipeline(
        network,
        monitor,
        0.01
    );

    pipeline.on("epoch", event => {
        console.log(
            `Epoch ${event.epoch}: ` +
            `loss=${event.loss.toFixed(6)}, ` +
            `gradient=${event.gradientNorm.toExponential(4)}, ` +
            `state=${event.gradientState}`
        );
    });

    const batch = [
        {
            sequence: [0.2, 0.4, 0.1, 0.3],
            target: 0.5
        },
        {
            sequence: [0.1, -0.2, 0.3, 0.2],
            target: -0.2
        }
    ];

    for (let i = 0; i < 10; i++) {
        await pipeline.trainBatch(batch);
    }

    const analysis = [
        ...analyzeSequenceLength(0.5, [5, 10, 20, 50, 100]),
        ...analyzeSequenceLength(1.5, [5, 10, 20, 50, 100])
    ];

    const report = {
        subject: "RNN Gradient Stability",
        gradientAnalysis: analysis,
        statistics: monitor.getStatistics(),
        finalParameters: {
            inputWeight: network.inputWeight,
            recurrentWeight: network.recurrentWeight,
            bias: network.bias
        }
    };

    await fs.writeFile(
        "rnn_gradient_report.json",
        JSON.stringify(report, null, 2),
        { encoding: "utf8", mode: 0o600 }
    );

    console.log("\nGradient statistics:");
    console.log(monitor.getStatistics());
    console.log("Report saved: rnn_gradient_report.json");
}

main().catch(error => {
    console.error("Training pipeline failed:", error.message);
    process.exitCode = 1;
});
