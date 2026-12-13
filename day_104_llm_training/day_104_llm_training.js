"use strict";

/**
 * LLM Pretraining Compute Estimator
 *
 * Node.js 18+
 *
 * Calculates dataset statistics, next-token prediction targets,
 * optimization steps, training FLOPs and GPU requirements.
 */

const DEFAULT_CONFIG = Object.freeze({
    datasetTokens: 1_000_000_000,
    modelParameters: 7_000_000_000,
    sequenceLength: 2048,
    batchSequences: 512,
    epochs: 1,
    peakGpuTflops: 312,
    utilization: 0.45,
    gpuCount: 8
});

function validateInteger(name, value) {
    if (
        !Number.isSafeInteger(value) ||
        value <= 0
    ) {
        throw new Error(
            `${name} must be a positive safe integer.`
        );
    }
}

function validateConfig(config) {
    const integerFields = [
        "datasetTokens",
        "modelParameters",
        "sequenceLength",
        "batchSequences",
        "epochs",
        "gpuCount"
    ];

    for (const field of integerFields) {
        validateInteger(field, config[field]);
    }

    if (
        typeof config.peakGpuTflops !== "number" ||
        !Number.isFinite(config.peakGpuTflops) ||
        config.peakGpuTflops <= 0
    ) {
        throw new Error(
            "GPU TFLOPS must be a positive finite number."
        );
    }

    if (
        typeof config.utilization !== "number" ||
        !Number.isFinite(config.utilization) ||
        config.utilization <= 0 ||
        config.utilization > 1
    ) {
        throw new Error(
            "Utilization must be greater than 0 and at most 1."
        );
    }

    if (config.datasetTokens < config.sequenceLength) {
        throw new Error(
            "Dataset must contain at least one complete sequence."
        );
    }
}

function ceilDivide(a, b) {
    return Math.floor((a + b - 1) / b);
}

function estimatePretraining(config) {
    validateConfig(config);

    const sequencesPerEpoch = ceilDivide(
        config.datasetTokens,
        config.sequenceLength
    );

    const totalSequences =
        sequencesPerEpoch * config.epochs;

    const trainingTokens =
        config.datasetTokens * config.epochs;

    const nextTokenTargets =
        (config.datasetTokens - sequencesPerEpoch) *
        config.epochs;

    const optimizationSteps = ceilDivide(
        totalSequences,
        config.batchSequences
    );

    const estimatedFlops =
        6 * config.modelParameters * trainingTokens;

    const effectiveClusterFlops =
        config.peakGpuTflops *
        1e12 *
        config.utilization *
        config.gpuCount;

    const wallClockSeconds =
        estimatedFlops / effectiveClusterFlops;

    const wallClockHours =
        wallClockSeconds / 3600;

    const totalGpuHours =
        wallClockHours * config.gpuCount;

    const results = {
        trainingTokens,
        sequencesPerEpoch,
        totalSequences,
        nextTokenTargets,
        optimizationSteps,
        estimatedFlops,
        wallClockSeconds,
        wallClockHours,
        totalGpuHours
    };

    for (const [key, value] of Object.entries(results)) {
        if (!Number.isFinite(value) || value < 0) {
            throw new Error(
                `Invalid calculated result: ${key}`
            );
        }
    }

    return results;
}

function format(value) {
    return value.toLocaleString("en-US", {
        maximumFractionDigits: 4
    });
}

function printReport(config, result) {
    console.log("\n" + "=".repeat(65));
    console.log("             LLM PRETRAINING COMPUTE REPORT");
    console.log("=".repeat(65));

    console.log("\nMODEL CONFIGURATION");

    console.log(
        `Model parameters       : ${format(config.modelParameters)}`
    );
    console.log(
        `Dataset tokens         : ${format(config.datasetTokens)}`
    );
    console.log(
        `Sequence length        : ${format(config.sequenceLength)}`
    );
    console.log(
        `Sequences per batch    : ${format(config.batchSequences)}`
    );
    console.log(`Training epochs        : ${config.epochs}`);
    console.log(`GPU count              : ${config.gpuCount}`);
    console.log(`Peak GPU TFLOPS        : ${config.peakGpuTflops}`);
    console.log(
        `GPU utilization        : ${(config.utilization * 100).toFixed(2)}%`
    );

    console.log("\nDATASET AND TRAINING");

    console.log(
        `Total training tokens  : ${format(result.trainingTokens)}`
    );
    console.log(
        `Sequences per epoch    : ${format(result.sequencesPerEpoch)}`
    );
    console.log(
        `Total sequences        : ${format(result.totalSequences)}`
    );
    console.log(
        `Next-token targets     : ${format(result.nextTokenTargets)}`
    );
    console.log(
        `Optimization steps     : ${format(result.optimizationSteps)}`
    );

    console.log("\nCOMPUTE REQUIREMENTS");

    console.log(
        `Estimated FLOPs        : ${result.estimatedFlops.toExponential(4)}`
    );
    console.log(
        `Wall-clock seconds     : ${format(result.wallClockSeconds)}`
    );
    console.log(
        `Wall-clock hours       : ${format(result.wallClockHours)}`
    );
    console.log(
        `Total GPU-hours        : ${format(result.totalGpuHours)}`
    );

    console.log("\nASSUMPTIONS");
    console.log("- Training FLOPs approximately equal 6 * parameters * tokens.");
    console.log("- Sequences are independently padded or truncated.");
    console.log("- GPU utilization accounts for effective hardware performance.");
    console.log("- Communication and data-loading overhead are excluded.");

    console.log("=".repeat(65));
}

function parseArguments(args) {
    const config = { ...DEFAULT_CONFIG };

    const mappings = {
        "--dataset-tokens": "datasetTokens",
        "--parameters": "modelParameters",
        "--sequence-length": "sequenceLength",
        "--batch-sequences": "batchSequences",
        "--epochs": "epochs",
        "--gpu-tflops": "peakGpuTflops",
        "--utilization": "utilization",
        "--gpus": "gpuCount"
    };

    for (let i = 0; i < args.length; i += 1) {
        const key = args[i];

        if (!(key in mappings)) {
            throw new Error(`Unknown argument: ${key}`);
        }

        if (i + 1 >= args.length) {
            throw new Error(`Missing value for ${key}`);
        }

        const value = Number(args[++i]);

        if (!Number.isFinite(value)) {
            throw new Error(`Invalid numeric value for ${key}`);
        }

        config[mappings[key]] = value;
    }

    return config;
}

function main() {
    try {
        const config = parseArguments(process.argv.slice(2));
        const result = estimatePretraining(config);

        printReport(config, result);
    } catch (error) {
        console.error(`Configuration error: ${error.message}`);
        process.exitCode = 1;
    }
}

if (require.main === module) {
    main();
}

module.exports = {
    validateConfig,
    estimatePretraining,
    DEFAULT_CONFIG
};
