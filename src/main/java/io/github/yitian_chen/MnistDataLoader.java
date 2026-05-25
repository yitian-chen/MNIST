package io.github.yitian_chen;

import java.io.*;

/**
 * Loads MNIST data from IDX format binary files.
 *
 * IDX file format:
 *   Images: [magic:0x803][numImages:4B][rows:4B][cols:4B][pixels: unsigned bytes]
 *   Labels: [magic:0x801][numLabels:4B][labels: unsigned bytes]
 */
public class MnistDataLoader {

    private final String basePath;

    public MnistDataLoader(String basePath) {
        this.basePath = basePath;
    }

    /**
     * Load MNIST images from an IDX3 file.
     * Returns a 2D array of shape [numImages][784] with pixel values normalized to [0, 1].
     */
    public double[][] loadImages(String filename) throws IOException {
        try (DataInputStream dis = new DataInputStream(
                new BufferedInputStream(new FileInputStream(basePath + filename)))) {
            int magic = dis.readInt();
            if (magic != 0x803) {
                throw new IOException("Invalid image file magic number: 0x"
                        + Integer.toHexString(magic).toUpperCase());
            }
            int numImages = dis.readInt();
            int numRows = dis.readInt();
            int numCols = dis.readInt();

            int pixelsPerImage = numRows * numCols;
            double[][] images = new double[numImages][pixelsPerImage];

            for (int i = 0; i < numImages; i++) {
                for (int j = 0; j < pixelsPerImage; j++) {
                    images[i][j] = dis.readUnsignedByte() / 255.0;
                }
            }
            return images;
        }
    }

    /**
     * Load MNIST labels from an IDX1 file.
     * Returns a byte array of length numLabels.
     */
    public byte[] loadLabels(String filename) throws IOException {
        try (DataInputStream dis = new DataInputStream(
                new BufferedInputStream(new FileInputStream(basePath + filename)))) {
            int magic = dis.readInt();
            if (magic != 0x801) {
                throw new IOException("Invalid label file magic number: 0x"
                        + Integer.toHexString(magic).toUpperCase());
            }
            int numLabels = dis.readInt();

            byte[] labels = new byte[numLabels];
            dis.readFully(labels);
            return labels;
        }
    }

    /**
     * Convert a digit label (0-9) to a one-hot encoded vector of length 10.
     */
    public static double[] oneHotEncode(byte label) {
        double[] oneHot = new double[10];
        oneHot[label & 0xFF] = 1.0;
        return oneHot;
    }
}
