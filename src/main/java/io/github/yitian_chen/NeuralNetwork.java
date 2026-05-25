package io.github.yitian_chen;

import org.ejml.simple.SimpleMatrix;

import java.io.*;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;

/**
 * Two-layer neural network with back-propagation for MNIST digit recognition.
 *
 * Architecture: 784 (input) -> 128 (hidden, sigmoid) -> 10 (output, sigmoid)
 * Loss: Mean Squared Error
 * Training: Mini-batch Stochastic Gradient Descent
 */
public class NeuralNetwork {

    private final int inputSize;
    private final int hiddenSize;
    private final int outputSize;
    private final double learningRate;
    private final Random random;

    private SimpleMatrix W1, b1, W2, b2;

    private static class ForwardResult {
        final SimpleMatrix z1, a1, z2, a2;

        ForwardResult(SimpleMatrix z1, SimpleMatrix a1, SimpleMatrix z2, SimpleMatrix a2) {
            this.z1 = z1;
            this.a1 = a1;
            this.z2 = z2;
            this.a2 = a2;
        }
    }

    public NeuralNetwork(int inputSize, int hiddenSize, int outputSize, double learningRate, Random random) {
        this.inputSize = inputSize;
        this.hiddenSize = hiddenSize;
        this.outputSize = outputSize;
        this.learningRate = learningRate;
        this.random = random;
        initWeights();
    }

    /**
     * Private constructor for loading pre-trained weights — skips initialization.
     */
    private NeuralNetwork(int inputSize, int hiddenSize, int outputSize) {
        this.inputSize = inputSize;
        this.hiddenSize = hiddenSize;
        this.outputSize = outputSize;
        this.learningRate = 0;
        this.random = null;
    }

    /**
     * Xavier (Glorot) uniform initialization for sigmoid activation.
     * W ~ Uniform(-sqrt(6/(fan_in+fan_out)), +sqrt(6/(fan_in+fan_out)))
     * Biases initialized to zero.
     */
    private void initWeights() {
        double bound1 = Math.sqrt(6.0 / (inputSize + hiddenSize));
        W1 = SimpleMatrix.random_DDRM(hiddenSize, inputSize, -bound1, bound1, random);
        b1 = new SimpleMatrix(hiddenSize, 1);

        double bound2 = Math.sqrt(6.0 / (hiddenSize + outputSize));
        W2 = SimpleMatrix.random_DDRM(outputSize, hiddenSize, -bound2, bound2, random);
        b2 = new SimpleMatrix(outputSize, 1);
    }

    /**
     * Forward pass for a single input sample.
     * z1 = W1*x + b1  ->  a1 = sigmoid(z1)
     * z2 = W2*a1 + b2 -> a2 = sigmoid(z2)
     */
    private ForwardResult forward(SimpleMatrix x) {
        SimpleMatrix z1 = W1.mult(x).plus(b1);
        SimpleMatrix a1 = Activation.sigmoid(z1);
        SimpleMatrix z2 = W2.mult(a1).plus(b2);
        SimpleMatrix a2 = Activation.sigmoid(z2);
        return new ForwardResult(z1, a1, z2, a2);
    }

    /**
     * Train one full epoch over all training data using mini-batch SGD.
     * Returns the average loss per sample.
     */
    public double trainEpoch(double[][] images, byte[] labels, int batchSize) {
        List<Integer> indices = new ArrayList<>(images.length);
        for (int i = 0; i < images.length; i++) {
            indices.add(i);
        }
        Collections.shuffle(indices, random);

        double totalLoss = 0;
        int numSamples = 0;

        for (int start = 0; start < indices.size(); start += batchSize) {
            int end = Math.min(start + batchSize, indices.size());
            int currentBatchSize = end - start;

            // Accumulate gradients over the mini-batch
            SimpleMatrix dW2_acc = new SimpleMatrix(outputSize, hiddenSize);
            SimpleMatrix db2_acc = new SimpleMatrix(outputSize, 1);
            SimpleMatrix dW1_acc = new SimpleMatrix(hiddenSize, inputSize);
            SimpleMatrix db1_acc = new SimpleMatrix(hiddenSize, 1);

            double batchLoss = 0;

            for (int i = start; i < end; i++) {
                int idx = indices.get(i);
                SimpleMatrix x = new SimpleMatrix(inputSize, 1, true, images[idx]);
                SimpleMatrix t = oneHotMatrix(labels[idx]);

                // Forward pass
                ForwardResult fr = forward(x);

                // MSE loss: L = 0.5 * sum((a2 - t)^2)
                SimpleMatrix diff = fr.a2.minus(t);
                batchLoss += 0.5 * diff.elementMult(diff).elementSum();

                // Backward pass (chain rule)
                // delta2 = (a2 - t) .* sigmoid'(z2) = (a2 - t) .* a2 .* (1 - a2)
                SimpleMatrix sigDeriv2 = Activation.sigmoidDerivativeFromOutput(fr.a2);
                SimpleMatrix delta2 = diff.elementMult(sigDeriv2);

                // delta1 = (W2^T * delta2) .* sigmoid'(z1) = (W2^T * delta2) .* a1 .* (1 - a1)
                SimpleMatrix sigDeriv1 = Activation.sigmoidDerivativeFromOutput(fr.a1);
                SimpleMatrix delta1 = W2.transpose().mult(delta2).elementMult(sigDeriv1);

                // Accumulate gradients
                dW2_acc = dW2_acc.plus(delta2.mult(fr.a1.transpose()));
                db2_acc = db2_acc.plus(delta2);
                dW1_acc = dW1_acc.plus(delta1.mult(x.transpose()));
                db1_acc = db1_acc.plus(delta1);
            }

            // Update weights: W = W - lr * (avg_gradient)
            double scale = learningRate / currentBatchSize;
            W2 = W2.minus(dW2_acc.scale(scale));
            b2 = b2.minus(db2_acc.scale(scale));
            W1 = W1.minus(dW1_acc.scale(scale));
            b1 = b1.minus(db1_acc.scale(scale));

            totalLoss += batchLoss;
            numSamples += currentBatchSize;
        }

        return totalLoss / numSamples;
    }

    /**
     * Predict the digit class for a single input.
     */
    public int predict(double[] input) {
        SimpleMatrix x = new SimpleMatrix(inputSize, 1, true, input);
        ForwardResult fr = forward(x);

        int maxIdx = 0;
        double maxVal = fr.a2.get(0, 0);
        for (int i = 1; i < outputSize; i++) {
            double val = fr.a2.get(i, 0);
            if (val > maxVal) {
                maxVal = val;
                maxIdx = i;
            }
        }
        return maxIdx;
    }

    /**
     * Predict class probabilities for all 10 digit classes.
     * Applies softmax normalization so outputs sum to 1, making them
     * directly comparable as confidence scores.
     */
    public double[] predictOutput(double[] input) {
        SimpleMatrix x = new SimpleMatrix(inputSize, 1, true, input);
        ForwardResult fr = forward(x);

        double[] output = new double[outputSize];
        double maxLogit = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < outputSize; i++) {
            output[i] = fr.a2.get(i, 0);
            if (output[i] > maxLogit) maxLogit = output[i];
        }

        // Softmax: subtract max for numerical stability
        double sum = 0;
        for (int i = 0; i < outputSize; i++) {
            output[i] = Math.exp(output[i] - maxLogit);
            sum += output[i];
        }
        for (int i = 0; i < outputSize; i++) {
            output[i] /= sum;
        }
        return output;
    }

    /**
     * Evaluate classification accuracy on a dataset.
     */
    public double evaluateAccuracy(double[][] images, byte[] labels) {
        int correct = 0;
        for (int i = 0; i < images.length; i++) {
            if (predict(images[i]) == (labels[i] & 0xFF)) {
                correct++;
            }
        }
        return (double) correct / images.length;
    }

    /**
     * Convert a label byte (0-9) to a 10x1 one-hot column vector.
     */
    private SimpleMatrix oneHotMatrix(byte label) {
        SimpleMatrix t = new SimpleMatrix(outputSize, 1);
        t.set(label & 0xFF, 0, 1.0);
        return t;
    }

    // ---- Model persistence ----

    /**
     * Save trained weights to a binary file.
     */
    public void saveWeights(String filePath) throws IOException {
        new File(filePath).getParentFile().mkdirs();
        try (DataOutputStream dos = new DataOutputStream(
                new BufferedOutputStream(new FileOutputStream(filePath)))) {
            dos.writeInt(inputSize);
            dos.writeInt(hiddenSize);
            dos.writeInt(outputSize);
            saveMatrix(dos, W1);
            saveMatrix(dos, b1);
            saveMatrix(dos, W2);
            saveMatrix(dos, b2);
        }
    }

    /**
     * Load trained weights from a binary file into this network.
     */
    public void loadWeights(String filePath) throws IOException {
        try (DataInputStream dis = new DataInputStream(
                new BufferedInputStream(new FileInputStream(filePath)))) {
            int is = dis.readInt();
            int hs = dis.readInt();
            int os = dis.readInt();
            if (is != inputSize || hs != hiddenSize || os != outputSize) {
                throw new IOException("Model architecture mismatch");
            }
            W1 = loadMatrix(dis);
            b1 = loadMatrix(dis);
            W2 = loadMatrix(dis);
            b2 = loadMatrix(dis);
        }
    }

    /**
     * Factory method: create a NeuralNetwork from a saved weights file.
     */
    public static NeuralNetwork loadFromFile(String filePath) throws IOException {
        try (DataInputStream dis = new DataInputStream(
                new BufferedInputStream(new FileInputStream(filePath)))) {
            int inputSize = dis.readInt();
            int hiddenSize = dis.readInt();
            int outputSize = dis.readInt();
            NeuralNetwork nn = new NeuralNetwork(inputSize, hiddenSize, outputSize);
            nn.W1 = loadMatrix(dis);
            nn.b1 = loadMatrix(dis);
            nn.W2 = loadMatrix(dis);
            nn.b2 = loadMatrix(dis);
            return nn;
        }
    }

    private void saveMatrix(DataOutputStream dos, SimpleMatrix m) throws IOException {
        dos.writeInt(m.numRows());
        dos.writeInt(m.numCols());
        for (int i = 0; i < m.numRows(); i++) {
            for (int j = 0; j < m.numCols(); j++) {
                dos.writeDouble(m.get(i, j));
            }
        }
    }

    private static SimpleMatrix loadMatrix(DataInputStream dis) throws IOException {
        int rows = dis.readInt();
        int cols = dis.readInt();
        SimpleMatrix m = new SimpleMatrix(rows, cols);
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                m.set(i, j, dis.readDouble());
            }
        }
        return m;
    }
}
