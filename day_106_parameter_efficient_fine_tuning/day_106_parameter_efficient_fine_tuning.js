"use strict";

/*
 * Parameter-Efficient Fine-Tuning Resource Estimator
 *
 * Supports:
 * - Full Fine-Tuning
 * - LoRA
 * - Adapter-Based Fine-Tuning
 * - QLoRA
 *
 * Runtime: Node.js 18+
 */

class ModelConfig {
    constructor(inputDim, outputDim, rank, adapterDim) {
        this.inputDim = inputDim;
        this.outputDim = outputDim;
        this.rank = rank;
        this.adapterDim = adapterDim;
        this.validate();
    }

    validate() {
        const values = {
            inputDim: this.inputDim,
            outputDim: this.outputDim,
            rank: this.rank,
            adapterDim: this.adapterDim
        };

        for (const [name, value] of Object.entries(values)) {
            if (
                !Number.isSafeInteger(value) ||
                value <= 0
            ) {
                throw new Error(`${name} must be a positive safe integer.`);
            }
        }

        if (this.rank > Math.min(this.inputDim, this.outputDim)) {
            throw new Error("LoRA rank exceeds the smaller model dimension.");
        }

        if (this.adapterDim > this.outputDim) {
            throw new Error("Adapter dimension exceeds output dimension.");
        }
    }
}

class PEFTEstimator {
    constructor(config) {
        this.config = config;
        this.baseParameters = config.inputDim * config.outputDim;

        if (!Number.isSafeInteger(this.baseParameters)) {
            throw new Error("Model parameter count exceeds safe integer limits.");
        }
    }

    estimate(method) {
        const normalized = method.toLowerCase();

        let trainable;
        let basePrecision;

        const { inputDim, outputDim, rank, adapterDim } = this.config;

        switch (normalized) {
            case "full":
                trainable = this.baseParameters;
                basePrecision = 32;
                break;

            case "lora":
                trainable = rank * (inputDim + outputDim);
                basePrecision = 32;
                break;

            case "adapter":
                trainable =
                    inputDim * adapterDim +
                    adapterDim * outputDim +
                    adapterDim +
                    outputDim;

                basePrecision = 32;
                break;

            case "qlora":
                trainable = rank * (inputDim + outputDim);
                basePrecision = 4;
                break;

            default:
                throw new Error(`Unsupported method: ${method}`);
        }

        if (!Number.isSafeInteger(trainable)) {
            throw new Error("Trainable parameter count exceeds safe integer limits.");
        }

        if (trainable > this.baseParameters) {
            throw new Error(
                `${normalized} has more trainable parameters than the base layer.`
            );
        }

        const frozen = this.baseParameters - trainable;

        const baseMemory = frozen * basePrecision / 8;
        const trainableMemory = trainable * 4;
        const gradientMemory = trainable * 4;
        const optimizerMemory = trainable * 8;

        const totalMemory =
            baseMemory +
            trainableMemory +
            gradientMemory +
            optimizerMemory;

        return {
            method: normalized.toUpperCase(),
            totalParameters: this.baseParameters,
            trainableParameters: trainable,
            frozenParameters: frozen,
            basePrecisionBits: basePrecision,
            baseMemoryBytes: baseMemory,
            trainableMemoryBytes: trainableMemory,
            gradientMemoryBytes: gradientMemory,
            optimizerMemoryBytes: optimizerMemory,
            totalMemoryBytes: totalMemory,
            reductionPercentage:
                (1 - trainable / this.baseParameters) * 100
        };
    }

    compare() {
        const methods = ["full", "lora", "adapter", "qlora"];
        const results = [];

        for (const method of methods) {
            try {
                results.push(this.estimate(method));
            } catch (error) {
                console.warn(`Skipping ${method.toUpperCase()}: ${error.message}`);
            }
        }

        return results;
    }
}

function formatBytes(bytes) {
    const units = ["B", "KB", "MB", "GB", "TB"];
    let size = bytes;

    for (const unit of units) {
        if (size < 1024 || unit === "TB") {
            return `${size.toFixed(2)} ${unit}`;
        }

        size /= 1024;
    }

    return `${size.toFixed(2)} TB`;
}

function displayResults(results) {
    if (results.length === 0) {
        console.log("No valid configurations available.");
        return;
    }

    console.log("\nPARAMETER-EFFICIENT FINE-TUNING COMPARISON");
    console.log("=".repeat(95));

    console.log(
        "METHOD".padEnd(12) +
        "TRAINABLE".padStart(15) +
        "FROZEN".padStart(15) +
        "REDUCTION".padStart(14) +
        "EST. MEMORY".padStart(20)
    );

    console.log("-".repeat(95));

    for (const result of results) {
        console.log(
            result.method.padEnd(12) +
            result.trainableParameters.toLocaleString("en-US").padStart(15) +
            result.frozenParameters.toLocaleString("en-US").padStart(15) +
            `${result.reductionPercentage.toFixed(2)}%`.padStart(14) +
            formatBytes(result.totalMemoryBytes).padStart(20)
        );
    }

    console.log("=".repeat(95));

    for (const result of results) {
        console.log(`\n${result.method}`);
        console.log(`  Base weights:      ${formatBytes(result.baseMemoryBytes)}`);
        console.log(`  Trainable weights: ${formatBytes(result.trainableMemoryBytes)}`);
        console.log(`  Gradients:         ${formatBytes(result.gradientMemoryBytes)}`);
        console.log(`  Adam states:       ${formatBytes(result.optimizerMemoryBytes)}`);
        console.log(`  Total:             ${formatBytes(result.totalMemoryBytes)}`);
    }
}

function parseArguments(args) {
    const config = {
        inputDim: 4096,
        outputDim: 4096,
        rank: 8,
        adapterDim: 64
    };

    const mapping = {
        "--input-dim": "inputDim",
        "--output-dim": "outputDim",
        "--rank": "rank",
        "--adapter-dim": "adapterDim"
    };

    for (let i = 0; i < args.length; i++) {
        const key = mapping[args[i]];

        if (!key) {
            throw new Error(`Unknown argument: ${args[i]}`);
        }

        const raw = args[++i];

        if (raw === undefined || !/^[1-9]\d*$/.test(raw)) {
            throw new Error(`Invalid value for ${args[i - 1]}.`);
        }

        const value = Number(raw);

        if (!Number.isSafeInteger(value)) {
            throw new Error("Argument exceeds safe integer limits.");
        }

        config[key] = value;
    }

    return config;
}

function main() {
    try {
        const config = new ModelConfig(
            ...Object.values(parseArguments(process.argv.slice(2)))
        );

        const estimator = new PEFTEstimator(config);
        displayResults(estimator.compare());

    } catch (error) {
        console.error(`Configuration error: ${error.message}`);
        process.exitCode = 1;
    }
}

if (require.main === module) {
    main();
}

module.exports = {
    ModelConfig,
    PEFTEstimator,
    formatBytes
};
