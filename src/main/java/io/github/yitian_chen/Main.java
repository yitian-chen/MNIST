package io.github.yitian_chen;

import java.io.IOException;
import java.util.Random;

/**
 * Entry point for MNIST handwritten digit recognition using a two-layer neural network
 * trained with back-propagation.
 */
public class Main {

    private static final String DATA_PATH = "source/";
    private static final int EPOCHS = 30;
    private static final int BATCH_SIZE = 32;
    private static final double LEARNING_RATE = 0.1;
    private static final int HIDDEN_SIZE = 128;
    private static final long RANDOM_SEED = 42;

    public static void main(String[] args) throws IOException {
        // 1. Load MNIST data
        System.out.println("Loading MNIST data...");
        MnistDataLoader loader = new MnistDataLoader(DATA_PATH);
        double[][] trainImages = loader.loadImages("train-images-idx3-ubyte");
        byte[] trainLabels = loader.loadLabels("train-labels-idx1-ubyte");
        double[][] testImages = loader.loadImages("t10k-images-idx3-ubyte");
        byte[] testLabels = loader.loadLabels("t10k-labels-idx1-ubyte");

        System.out.printf("Train: %d images, Test: %d images%n%n",
                trainImages.length, testImages.length);
        System.out.println("Architecture: 784 -> 128 (Sigmoid) -> 10 (Sigmoid)");
        System.out.println("Loss: MSE  |  Optimizer: Mini-batch SGD");
        System.out.printf("Learning rate: %.1f  |  Batch size: %d  |  Epochs: %d%n%n",
                LEARNING_RATE, BATCH_SIZE, EPOCHS);

        // 2. Create network
        NeuralNetwork nn = new NeuralNetwork(784, HIDDEN_SIZE, 10, LEARNING_RATE,
                new Random(RANDOM_SEED));

        // 3. Training loop
        System.out.printf("%5s | %8s | %9s | %9s | %s%n",
                "Epoch", "Loss", "Train Acc", "Test Acc", "Time");
        System.out.println("------:|----------:|----------:|----------:|-----:");

        for (int epoch = 1; epoch <= EPOCHS; epoch++) {
            long startTime = System.currentTimeMillis();

            double trainLoss = nn.trainEpoch(trainImages, trainLabels, BATCH_SIZE);
            double trainAcc = nn.evaluateAccuracy(trainImages, trainLabels);
            double testAcc = nn.evaluateAccuracy(testImages, testLabels);

            long elapsed = System.currentTimeMillis() - startTime;

            System.out.printf("%5d | %8.6f | %9.4f | %9.4f | %dms%n",
                    epoch, trainLoss, trainAcc, testAcc, elapsed);
        }

        // 4. Final result
        double finalAcc = nn.evaluateAccuracy(testImages, testLabels);
        System.out.printf("%nFinal Test Accuracy: %.4f (%.2f%%)%n", finalAcc, finalAcc * 100);

        // 5. Save trained model
        nn.saveWeights("model/weights.dat");
        System.out.println("Model saved to model/weights.dat");
    }
}
