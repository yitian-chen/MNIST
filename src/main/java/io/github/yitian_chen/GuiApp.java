package io.github.yitian_chen;

import org.ejml.simple.SimpleMatrix;

import javax.swing.*;
import java.awt.*;
import java.awt.event.MouseAdapter;
import java.awt.event.MouseEvent;
import java.awt.image.BufferedImage;
import java.io.*;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * Swing GUI for MNIST handwritten digit recognition.
 *
 * Features:
 * - 280x280 drawing canvas (mouse-draw a digit)
 * - Real-time prediction with confidence bars for all 10 digits
 * - Auto-trains model on first launch with progress dialog
 * - Subsequent launches load saved model instantly
 */
public class GuiApp {

    private static final String MODEL_PATH = "model/weights.dat";
    private static final String DATA_PATH = "source/";
    private static final int EPOCHS = 30;
    private static final int BATCH_SIZE = 32;
    private static final double LEARNING_RATE = 0.1;
    private static final int HIDDEN_SIZE = 128;
    private static final long RANDOM_SEED = 42;
    private static final int CANVAS_SIZE = 280;
    private static final int MNIST_SIZE = 28;
    private static final float BRUSH_SIZE = 30f;
    private static final Color BAR_COLOR = new Color(70, 130, 180);
    private static final Color TOP_BAR_COLOR = new Color(34, 139, 34);

    private NeuralNetwork network;
    private JFrame frame;
    private DrawingCanvas canvas;
    private JLabel resultDigitLabel;
    private JPanel barsPanel;
    private JLabel[] confidenceLabels;
    private JProgressBar[] confidenceBars;

    public static void main(String[] args) {
        System.setProperty("apple.awt.application.name", "MNIST 手写数字识别");
        SwingUtilities.invokeLater(GuiApp::new);
    }

    public GuiApp() {
        loadOrTrainModel();
        buildUI();
    }

    // ---- Model loading / training ----

    private void loadOrTrainModel() {
        File modelFile = new File(MODEL_PATH);
        if (modelFile.exists()) {
            try {
                network = NeuralNetwork.loadFromFile(MODEL_PATH);
                return;
            } catch (IOException e) {
                System.err.println("模型加载失败，将重新训练: " + e.getMessage());
            }
        }
        trainModelWithProgress();
    }

    private void trainModelWithProgress() {
        JDialog dialog = new JDialog((Frame) null, "首次使用 — 训练模型", true);
        dialog.setSize(420, 150);
        dialog.setResizable(false);
        dialog.setLocationRelativeTo(null);
        dialog.setLayout(new BorderLayout(10, 10));

        JLabel statusLabel = new JLabel("正在加载 MNIST 数据...", SwingConstants.CENTER);
        statusLabel.setFont(new Font("SansSerif", Font.PLAIN, 14));

        JProgressBar progressBar = new JProgressBar(0, EPOCHS);
        progressBar.setStringPainted(true);
        progressBar.setFont(new Font("SansSerif", Font.PLAIN, 12));

        JPanel panel = new JPanel(new BorderLayout(10, 15));
        panel.setBorder(BorderFactory.createEmptyBorder(20, 20, 20, 20));
        panel.add(statusLabel, BorderLayout.NORTH);
        panel.add(progressBar, BorderLayout.CENTER);
        dialog.add(panel);

        SwingWorker<Void, Integer> worker = new SwingWorker<>() {
            @Override
            protected Void doInBackground() throws Exception {
                MnistDataLoader loader = new MnistDataLoader(DATA_PATH);
                double[][] trainImages = loader.loadImages("train-images-idx3-ubyte");
                byte[] trainLabels = loader.loadLabels("train-labels-idx1-ubyte");

                network = new NeuralNetwork(784, HIDDEN_SIZE, 10, LEARNING_RATE, new Random(RANDOM_SEED));

                for (int epoch = 0; epoch < EPOCHS; epoch++) {
                    network.trainEpoch(trainImages, trainLabels, BATCH_SIZE);
                    publish(epoch + 1);
                }
                network.saveWeights(MODEL_PATH);
                return null;
            }

            @Override
            protected void process(List<Integer> chunks) {
                int epoch = chunks.get(chunks.size() - 1);
                progressBar.setValue(epoch);
                statusLabel.setText("训练中...  Epoch " + epoch + " / " + EPOCHS);
            }

            @Override
            protected void done() {
                dialog.dispose();
            }
        };

        worker.execute();
        dialog.setVisible(true);
    }

    // ---- UI construction ----

    private void buildUI() {
        frame = new JFrame("MNIST 手写数字识别");
        frame.setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
        frame.setLayout(new BorderLayout(10, 10));

        canvas = new DrawingCanvas();

        JPanel leftPanel = new JPanel(new BorderLayout());
        leftPanel.setBorder(BorderFactory.createTitledBorder("手写区域"));
        leftPanel.add(canvas, BorderLayout.CENTER);
        leftPanel.setPreferredSize(new Dimension(CANVAS_SIZE + 30, CANVAS_SIZE + 110));

        JPanel rightPanel = buildResultPanel();

        JPanel controlPanel = buildControlPanel();

        JPanel mainPanel = new JPanel(new BorderLayout(15, 10));
        mainPanel.setBorder(BorderFactory.createEmptyBorder(15, 15, 10, 15));
        mainPanel.add(leftPanel, BorderLayout.CENTER);
        mainPanel.add(rightPanel, BorderLayout.EAST);
        mainPanel.add(controlPanel, BorderLayout.SOUTH);

        frame.add(mainPanel);
        frame.pack();
        frame.setResizable(false);
        frame.setLocationRelativeTo(null);
        frame.setVisible(true);
    }

    private JPanel buildResultPanel() {
        JPanel panel = new JPanel();
        panel.setLayout(new BoxLayout(panel, BoxLayout.Y_AXIS));
        panel.setBorder(BorderFactory.createTitledBorder("识别结果"));
        panel.setPreferredSize(new Dimension(260, CANVAS_SIZE + 100));

        resultDigitLabel = new JLabel("?", SwingConstants.CENTER);
        resultDigitLabel.setFont(new Font("SansSerif", Font.BOLD, 56));
        resultDigitLabel.setForeground(new Color(50, 50, 50));
        resultDigitLabel.setAlignmentX(Component.CENTER_ALIGNMENT);
        resultDigitLabel.setMaximumSize(new Dimension(260, 75));

        panel.add(resultDigitLabel);
        panel.add(Box.createVerticalStrut(5));

        JLabel hintLabel = new JLabel("置信度", SwingConstants.LEFT);
        hintLabel.setFont(new Font("SansSerif", Font.PLAIN, 11));
        hintLabel.setForeground(Color.GRAY);
        hintLabel.setAlignmentX(Component.LEFT_ALIGNMENT);
        panel.add(hintLabel);
        panel.add(Box.createVerticalStrut(2));

        barsPanel = new JPanel();
        barsPanel.setLayout(new BoxLayout(barsPanel, BoxLayout.Y_AXIS));
        confidenceLabels = new JLabel[10];
        confidenceBars = new JProgressBar[10];

        for (int i = 0; i < 10; i++) {
            JPanel row = new JPanel(new BorderLayout(5, 0));
            row.setMaximumSize(new Dimension(240, 20));

            JLabel label = new JLabel(String.valueOf(i), SwingConstants.CENTER);
            label.setFont(new Font("SansSerif", Font.BOLD, 13));
            label.setPreferredSize(new Dimension(22, 18));
            row.add(label, BorderLayout.WEST);

            JProgressBar bar = new JProgressBar(0, 100);
            bar.setStringPainted(false);
            bar.setForeground(BAR_COLOR);
            bar.setPreferredSize(new Dimension(180, 16));
            row.add(bar, BorderLayout.CENTER);

            JLabel pctLabel = new JLabel(" 0%", SwingConstants.LEFT);
            pctLabel.setFont(new Font("SansSerif", Font.PLAIN, 11));
            pctLabel.setPreferredSize(new Dimension(38, 18));
            row.add(pctLabel, BorderLayout.EAST);

            confidenceBars[i] = bar;
            confidenceLabels[i] = pctLabel;
            barsPanel.add(row);
        }

        panel.add(barsPanel);
        return panel;
    }

    private JPanel buildControlPanel() {
        JPanel panel = new JPanel(new FlowLayout(FlowLayout.CENTER, 20, 5));

        JButton predictBtn = new JButton("识别");
        predictBtn.setFont(new Font("SansSerif", Font.BOLD, 16));
        predictBtn.setPreferredSize(new Dimension(120, 40));
        predictBtn.addActionListener(e -> doPredict());

        JButton clearBtn = new JButton("清除");
        clearBtn.setFont(new Font("SansSerif", Font.PLAIN, 16));
        clearBtn.setPreferredSize(new Dimension(120, 40));
        clearBtn.addActionListener(e -> {
            canvas.clear();
            resetResult();
        });

        panel.add(predictBtn);
        panel.add(clearBtn);
        return panel;
    }

    // ---- Actions ----

    private void doPredict() {
        double[] imageData = canvas.getImageData();

        // Check if anything is drawn
        boolean hasContent = false;
        for (double v : imageData) {
            if (v > 0.01) { hasContent = true; break; }
        }
        if (!hasContent) {
            resultDigitLabel.setText("?");
            return;
        }

        double[] output = network.predictOutput(imageData);
        int predicted = network.predict(imageData);

        // Update result display
        resultDigitLabel.setText(String.valueOf(predicted));
        resultDigitLabel.setForeground(new Color(34, 139, 34));

        for (int i = 0; i < 10; i++) {
            int pct = (int) Math.round(output[i] * 100);
            confidenceBars[i].setValue(pct);
            confidenceLabels[i].setText(String.format("%2d%%", pct));

            if (i == predicted) {
                confidenceBars[i].setForeground(TOP_BAR_COLOR);
                confidenceLabels[i].setFont(
                        confidenceLabels[i].getFont().deriveFont(Font.BOLD, 12f));
            } else {
                confidenceBars[i].setForeground(BAR_COLOR);
                confidenceLabels[i].setFont(
                        confidenceLabels[i].getFont().deriveFont(Font.PLAIN, 11f));
            }
        }
    }

    private void resetResult() {
        resultDigitLabel.setText("?");
        resultDigitLabel.setForeground(new Color(50, 50, 50));
        for (int i = 0; i < 10; i++) {
            confidenceBars[i].setValue(0);
            confidenceBars[i].setForeground(BAR_COLOR);
            confidenceLabels[i].setText(" 0%");
            confidenceLabels[i].setFont(confidenceLabels[i].getFont().deriveFont(Font.PLAIN, 11f));
        }
    }

    // ---- Drawing canvas ----

    private static class DrawingCanvas extends JPanel {
        private final BufferedImage image;
        private int lastX = -1, lastY = -1;

        DrawingCanvas() {
            setPreferredSize(new Dimension(CANVAS_SIZE, CANVAS_SIZE));
            setBorder(BorderFactory.createLineBorder(Color.DARK_GRAY));
            setCursor(Cursor.getPredefinedCursor(Cursor.CROSSHAIR_CURSOR));

            image = new BufferedImage(CANVAS_SIZE, CANVAS_SIZE, BufferedImage.TYPE_BYTE_GRAY);
            clear();

            MouseAdapter adapter = new MouseAdapter() {
                @Override
                public void mousePressed(MouseEvent e) {
                    lastX = clampX(e.getX());
                    lastY = clampY(e.getY());
                    drawPoint(lastX, lastY);
                }

                @Override
                public void mouseDragged(MouseEvent e) {
                    int x = clampX(e.getX());
                    int y = clampY(e.getY());
                    drawLine(lastX, lastY, x, y);
                    lastX = x;
                    lastY = y;
                }

                @Override
                public void mouseReleased(MouseEvent e) {
                    lastX = -1;
                    lastY = -1;
                }
            };
            addMouseListener(adapter);
            addMouseMotionListener(adapter);
        }

        private int clampX(int x) {
            return Math.max(0, Math.min(x, CANVAS_SIZE - 1));
        }

        private int clampY(int y) {
            return Math.max(0, Math.min(y, CANVAS_SIZE - 1));
        }

        private void drawPoint(int x, int y) {
            Graphics2D g2 = image.createGraphics();
            g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
            g2.setColor(Color.BLACK);
            int r = (int) BRUSH_SIZE / 2;
            g2.fillOval(x - r, y - r, (int) BRUSH_SIZE, (int) BRUSH_SIZE);
            g2.dispose();
            repaint();
        }

        private void drawLine(int x1, int y1, int x2, int y2) {
            Graphics2D g2 = image.createGraphics();
            g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
            g2.setColor(Color.BLACK);
            g2.setStroke(new BasicStroke(BRUSH_SIZE, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
            g2.drawLine(x1, y1, x2, y2);
            g2.dispose();
            repaint();
        }

        /**
         * Convert the 280x280 drawing to a 784-element array matching MNIST format.
         *
         * Pipeline: downsample (10x10 avg) -> invert -> Gaussian blur -> center.
         */
        double[] getImageData() {
            // 1. Downsample 280x280 -> 28x28, invert to match MNIST (stroke=1, bg=0)
            double[] data = new double[MNIST_SIZE * MNIST_SIZE];
            for (int row = 0; row < MNIST_SIZE; row++) {
                for (int col = 0; col < MNIST_SIZE; col++) {
                    double sum = 0;
                    for (int y = row * 10; y < (row + 1) * 10; y++) {
                        for (int x = col * 10; x < (col + 1) * 10; x++) {
                            int gray = (image.getRGB(x, y) >> 16) & 0xFF;
                            sum += gray;
                        }
                    }
                    data[row * MNIST_SIZE + col] = 1.0 - (sum / 25500.0);
                }
            }

            // 2. Apply Gaussian blur to soften edges (matches MNIST anti-aliasing)
            data = applyGaussianBlur(data);

            // 3. Center the digit using center-of-mass
            data = centerDigit(data);

            return data;
        }

        /**
         * 3x3 Gaussian blur: kernel [[1,2,1],[2,4,2],[1,2,1]] / 16
         */
        private double[] applyGaussianBlur(double[] data) {
            double[] result = new double[MNIST_SIZE * MNIST_SIZE];
            for (int r = 0; r < MNIST_SIZE; r++) {
                for (int c = 0; c < MNIST_SIZE; c++) {
                    double sum = 0;
                    for (int dr = -1; dr <= 1; dr++) {
                        for (int dc = -1; dc <= 1; dc++) {
                            int nr = r + dr, nc = c + dc;
                            if (nr >= 0 && nr < MNIST_SIZE && nc >= 0 && nc < MNIST_SIZE) {
                                int w = (1 + (dr == 0 ? 1 : 0)) * (1 + (dc == 0 ? 1 : 0));
                                sum += data[nr * MNIST_SIZE + nc] * w;
                            }
                        }
                    }
                    result[r * MNIST_SIZE + c] = sum / 16.0;
                }
            }
            return result;
        }

        /**
         * Shift the digit so its center of mass aligns with the image center.
         * Clamps shift to avoid clipping the digit.
         */
        private double[] centerDigit(double[] data) {
            double totalMass = 0, sumR = 0, sumC = 0;
            for (int r = 0; r < MNIST_SIZE; r++) {
                for (int c = 0; c < MNIST_SIZE; c++) {
                    double v = data[r * MNIST_SIZE + c];
                    totalMass += v;
                    sumR += r * v;
                    sumC += c * v;
                }
            }
            if (totalMass < 0.01) return data;

            int cx = (int) Math.round(sumC / totalMass);
            int cy = (int) Math.round(sumR / totalMass);
            int shiftX = Math.max(-4, Math.min(4, MNIST_SIZE / 2 - cx));
            int shiftY = Math.max(-4, Math.min(4, MNIST_SIZE / 2 - cy));

            double[] centered = new double[MNIST_SIZE * MNIST_SIZE];
            for (int r = 0; r < MNIST_SIZE; r++) {
                for (int c = 0; c < MNIST_SIZE; c++) {
                    int sr = r - shiftY;
                    int sc = c - shiftX;
                    if (sr >= 0 && sr < MNIST_SIZE && sc >= 0 && sc < MNIST_SIZE) {
                        centered[r * MNIST_SIZE + c] = data[sr * MNIST_SIZE + sc];
                    }
                }
            }
            return centered;
        }

        void clear() {
            Graphics2D g2 = image.createGraphics();
            g2.setColor(Color.WHITE);
            g2.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
            g2.dispose();
            repaint();
        }

        @Override
        protected void paintComponent(Graphics g) {
            super.paintComponent(g);
            g.drawImage(image, 0, 0, null);
        }
    }
}
