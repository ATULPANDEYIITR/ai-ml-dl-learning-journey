"use strict";

/**
 * LLM Fine-Tuning Readiness Analyzer
 *
 * Supports:
 *   - Full fine-tuning
 *   - Instruction tuning
 *   - Supervised fine-tuning (SFT)
 *
 * Runtime: Node.js 18+
 * Dependencies: None
 *
 * Input: UTF-8 TSV containing instruction, input, output columns.
 */

const fs = require("node:fs");
const crypto = require("node:crypto");
const path = require("node:path");

const MODES = new Set(["full", "instruction", "sft"]);
const MAX_FILE_SIZE = 500 * 1024 * 1024;
const MAX_FIELD_LENGTH = 100000;

function parseArguments(args) {
    const config = {
        dataset: null,
        mode: "sft",
        parameters: 7000000000,
        epochs: 3,
        batchSize: 4,
        sequenceLength: 2048,
        validationPercent: 20,
        report: null
    };

    const options = {
        "--mode": "mode",
        "--parameters": "parameters",
        "--epochs": "epochs",
        "--batch-size": "batchSize",
        "--sequence-length": "sequenceLength",
        "--validation-percent": "validationPercent",
        "--report": "report"
    };

    for (let i = 0; i < args.length; i++) {
        const argument = args[i];

        if (!argument.startsWith("--")) {
            if (config.dataset !== null) {
                throw new Error("Only one dataset path is allowed.");
            }
            config.dataset = argument;
            continue;
        }

        const key = options[argument];

        if (!key || i + 1 >= args.length) {
            throw new Error(`Invalid or incomplete option: ${argument}`);
        }

        config[key] = args[++i];
    }

    if (!config.dataset) {
        throw new Error(
            "Usage: node finetune.js dataset.tsv " +
            "[--mode sft|instruction|full]"
        );
    }

    if (!MODES.has(config.mode)) {
        throw new Error("Mode must be full, instruction, or sft.");
    }

    for (const key of [
        "parameters",
        "epochs",
        "batchSize",
        "sequenceLength"
    ]) {
        config[key] = Number(config[key]);

        if (!Number.isSafeInteger(config[key]) || config[key] <= 0) {
            throw new Error(`${key} must be a positive safe integer.`);
        }
    }

    config.validationPercent = Number(config.validationPercent);

    if (
        !Number.isFinite(config.validationPercent) ||
        config.validationPercent < 1 ||
        config.validationPercent > 49
    ) {
        throw new Error("Validation percentage must be between 1 and 49.");
    }

    return config;
}

function parseTSV(content) {
    const lines = content.replace(/^\uFEFF/, "").split(/\r?\n/);

    if (lines.length < 2) {
        throw new Error("Dataset must contain a header and data records.");
    }

    const headers = lines[0].split("\t");

    const required = ["instruction", "input", "output"];

    for (const field of required) {
        if (!headers.includes(field)) {
            throw new Error(`Missing required column: ${field}`);
        }
    }

    const indexes = Object.fromEntries(
        required.map(field => [field, headers.indexOf(field)])
    );

    const records = [];
    const rejected = [];

    for (let i = 1; i < lines.length; i++) {
        if (lines[i].length === 0) continue;

        const columns = lines[i].split("\t");

        if (columns.length !== headers.length) {
            rejected.push({
                line: i + 1,
                errors: ["Incorrect number of TSV columns"]
            });
            continue;
        }

        const record = {};

        for (const field of required) {
            record[field] = columns[indexes[field]].trim();
        }

        const errors = [];

        if (!record.instruction) errors.push("Missing instruction");
        if (!record.output) errors.push("Missing output");

        for (const field of required) {
            if (record[field].length > MAX_FIELD_LENGTH) {
                errors.push(`${field} exceeds maximum length`);
            }
        }

        if (errors.length) {
            rejected.push({ line: i + 1, errors });
        } else {
            records.push({ record, line: i + 1 });
        }
    }

    return { records, rejected };
}

function fingerprint(record) {
    return crypto.createHash("sha256")
        .update(JSON.stringify([
            record.instruction,
            record.input,
            record.output
        ]), "utf8")
        .digest("hex");
}

function estimateTokens(text) {
    return Math.max(
        1,
        Math.ceil(Buffer.byteLength(text, "utf8") / 4)
    );
}

function analyze(config) {
    const datasetPath = path.resolve(config.dataset);

    const stats = fs.statSync(datasetPath);

    if (!stats.isFile()) {
        throw new Error("Dataset path must identify a regular file.");
    }

    if (stats.size > MAX_FILE_SIZE) {
        throw new Error("Dataset exceeds the 500 MB safety limit.");
    }

    const content = fs.readFileSync(datasetPath, "utf8");

    const { records, rejected } = parseTSV(content);

    const unique = new Set();
    const accepted = [];
    let duplicates = 0;

    const tokenTotals = {
        total: 0,
        instruction: 0,
        output: 0
    };

    for (const { record, line } of records) {
        const hash = fingerprint(record);

        if (unique.has(hash)) {
            duplicates++;
            continue;
        }

        unique.add(hash);

        const prompt = record.input
            ? `${record.instruction}\n${record.input}`
            : record.instruction;

        const text = config.mode === "instruction"
            ? prompt
            : `${prompt}\n${record.output}`;

        const tokens = estimateTokens(text);

        if (tokens > config.sequenceLength) {
            rejected.push({
                line,
                errors: [
                    `Estimated sequence length ${tokens} exceeds limit`
                ]
            });
            continue;
        }

        const instructionTokens = estimateTokens(record.instruction);
        const outputTokens = estimateTokens(record.output);

        accepted.push(tokens);

        tokenTotals.total += tokens;
        tokenTotals.instruction += instructionTokens;
        tokenTotals.output += outputTokens;
    }

    const total = accepted.length;

    if (total < 2) {
        throw new Error(
            "At least two unique valid records are required."
        );
    }

    const validation = Math.max(
        1,
        Math.round(total * config.validationPercent / 100)
    );

    if (validation >= total) {
        throw new Error("No training records remain after splitting.");
    }

    const training = total - validation;
    const stepsPerEpoch = Math.ceil(training / config.batchSize);

    const parameterStorageBytes = config.parameters * 4;
    const trainingMemoryBytes = config.parameters * 16;

    return {
        project: "LLM Fine-Tuning Readiness Analyzer",
        mode: config.mode,
        dataset: datasetPath,

        datasetAnalysis: {
            uniqueValidRecords: total,
            trainingRecords: training,
            validationRecords: validation,
            rejectedRecords: rejected.length,
            duplicateRecords: duplicates,
            rejectionDetails: rejected
        },

        tokenAnalysis: {
            estimatedTotalTokens: tokenTotals.total,
            instructionTokens: tokenTotals.instruction,
            outputTokens: tokenTotals.output,
            averageTokensPerRecord: Number(
                (tokenTotals.total / total).toFixed(2)
            )
        },

        trainingPlan: {
            epochs: config.epochs,
            batchSize: config.batchSize,
            sequenceLength: config.sequenceLength,
            stepsPerEpoch,
            totalOptimizerSteps: stepsPerEpoch * config.epochs,
            parameters: config.parameters,
            parameterStorageGB: Number(
                (parameterStorageBytes / 1e9).toFixed(3)
            ),
            estimatedTrainingMemoryGB: Number(
                (trainingMemoryBytes / 1e9).toFixed(3)
            ),
            memoryNote:
                "FP32 Adam approximation: weights, gradients and two " +
                "optimizer states. Excludes activations, temporary " +
                "buffers and framework overhead."
        },

        recommendations: [
            "Full fine-tuning updates all model parameters.",
            "Instruction tuning improves instruction-following behavior.",
            "SFT trains using labeled input-output demonstrations.",
            "Consider LoRA or QLoRA when GPU memory is limited.",
            "Monitor training and validation loss.",
            "Keep validation records separate from training records."
        ]
    };
}

function main() {
    try {
        const config = parseArguments(process.argv.slice(2));
        const report = analyze(config);

        const output = JSON.stringify(report, null, 2);

        if (config.report) {
            fs.writeFileSync(
                path.resolve(config.report),
                output + "\n",
                { encoding: "utf8", flag: "wx" }
            );
        }

        process.stdout.write(output + "\n");
    } catch (error) {
        process.stderr.write(`ERROR: ${error.message}\n`);
        process.exitCode = 1;
    }
}

main();
