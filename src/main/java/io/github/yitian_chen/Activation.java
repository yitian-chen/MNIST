package io.github.yitian_chen;

import org.ejml.simple.SimpleMatrix;

/**
 * Sigmoid activation function and its derivative.
 */
public final class Activation {

    private Activation() {
    }

    /**
     * Numerically stable sigmoid function.
     */
    public static double sigmoid(double x) {
        if (x >= 0) {
            return 1.0 / (1.0 + Math.exp(-x));
        } else {
            double ex = Math.exp(x);
            return ex / (1.0 + ex);
        }
    }

    /**
     * Element-wise sigmoid on a matrix.
     */
    public static SimpleMatrix sigmoid(SimpleMatrix m) {
        SimpleMatrix result = new SimpleMatrix(m.numRows(), m.numCols());
        for (int i = 0; i < m.numRows(); i++) {
            for (int j = 0; j < m.numCols(); j++) {
                result.set(i, j, sigmoid(m.get(i, j)));
            }
        }
        return result;
    }

    /**
     * Derivative of sigmoid, given the already-activated output a = sigmoid(z).
     * sigmoid'(z) = a * (1 - a)
     */
    public static SimpleMatrix sigmoidDerivativeFromOutput(SimpleMatrix a) {
        SimpleMatrix result = new SimpleMatrix(a.numRows(), a.numCols());
        for (int i = 0; i < a.numRows(); i++) {
            for (int j = 0; j < a.numCols(); j++) {
                double val = a.get(i, j);
                result.set(i, j, val * (1.0 - val));
            }
        }
        return result;
    }
}
