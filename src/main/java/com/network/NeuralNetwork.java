package com.network;
 
import java.util.Arrays;
import java.util.Random;

public class NeuralNetwork {

    /**
     * Clase interna que representa una capa de la red (múltiples neuronas).
     * Contiene las matrices de Pesos (W) y los Sesgos (b).
     */
    private static class Layer {
        // W y B son MATRICES/VECTORES para manejar MÚLTIPLES neuronas en la capa
        public double[][] weights; // Matriz W: [neuronas_output][neuronas_input]
        public double[] biases;    // Vector b: [neuronas_output]

        // Variables de caché necesarias para la Retropropagación (FASE 3)
        public double[] lastInputs; // Entrada de la capa
        public double[] lastZ;      // Salida Lineal (W*x + b)
        public double[] lastOutput; // Salida Activada (ReLU(Z))

        private final Random random = new Random();

        public Layer(int inputSize, int outputSize) {
            this.weights = new double[outputSize][inputSize];
            this.biases = new double[outputSize];

            // Inicialización de Pesos pequeños (Heurística de Kaiming/Xavier simplificada)
            for (int i = 0; i < outputSize; i++) {
                this.biases[i] = random.nextDouble() * 0.1;
                for (int j = 0; j < inputSize; j++) {
                    this.weights[i][j] = random.nextDouble() * 0.1;
                }
            }
        }

        /**
         * Función de Activación: ReLU(z)
         */
        private double relu(double z) {
            return Math.max(0, z);
        }

        /**
         * Derivada de ReLU: f'(z)
         */
        private double reluDerivative(double z) {
            return z > 0 ? 1.0 : 0.0;
        }

        // ==========================================================
        // FASE 1: Propagación Adelante (Forward Pass)
        // ==========================================================
        public double[] forward(double[] inputs) {
            this.lastInputs = inputs;
            this.lastZ = new double[weights.length];
            this.lastOutput = new double[weights.length];

            for (int i = 0; i < weights.length; i++) { // Iteramos sobre cada neurona en la capa
                double z = 0.0;
                for (int j = 0; j < inputs.length; j++) { // Multiplicación Matriz-Vector (W * x)
                    z += inputs[j] * weights[i][j];
                }
                z += biases[i]; // + b

                lastZ[i] = z;
                lastOutput[i] = relu(z);
            }
            return lastOutput;
        }

        // ==========================================================
        // FASE 3/4: Retropropagación y Actualización
        // ==========================================================
        /**
         * Ejecuta la Retropropagación en esta capa y devuelve el gradiente para la capa anterior.
         * @param dOutput Gradiente de la pérdida respecto a la salida de esta capa (viene de la capa siguiente).
         * @param learningRate Tasa de aprendizaje.
         * @return Gradiente de la pérdida respecto a la entrada de esta capa (para la capa anterior).
         */
        public double[] backward(double[] dOutput, double learningRate) {
            
            // 1. Calcular dLoss/dZ (Aplicar la derivada de ReLU)
            double[] dLoss_dZ = new double[lastZ.length];
            for (int i = 0; i < lastZ.length; i++) {
                // dLoss/dZ = (dLoss/dOutput) * f'(Z)
                dLoss_dZ[i] = dOutput[i] * reluDerivative(lastZ[i]);
            }

            // 2. Calcular Gradientes para Actualización (FASE 3)
            double[] dLoss_dInput = new double[lastInputs.length];
            
            // Iterar sobre cada neurona de salida (i) y cada entrada (j)
            for (int i = 0; i < weights.length; i++) {
                // dLoss/dBias: dLoss/dZ * 1.0
                double dLoss_dBias = dLoss_dZ[i];
                
                for (int j = 0; j < lastInputs.length; j++) {
                    // dLoss/dWi,j = dLoss/dZ * Input[j]
                    double dLoss_dWi = dLoss_dZ[i] * lastInputs[j];
                    
                    // Cálculo del gradiente que va a la capa anterior (Regla de la Cadena)
                    // dLoss/dInput[j] = Sumatoria de (dLoss/dZ[i] * W[i][j])
                    dLoss_dInput[j] += dLoss_dZ[i] * weights[i][j];

                    // 3. Actualización de Pesos (FASE 4)
                    weights[i][j] -= learningRate * dLoss_dWi;
                }
                biases[i] -= learningRate * dLoss_dBias;
            }
            
            // Devolvemos el gradiente a la capa anterior
            return dLoss_dInput;
        }
    }

    // ==========================================================
    // Clase principal de la Red Neuronal
    // ==========================================================

    private final Layer[] layers;
    private final double learningRate;

    public NeuralNetwork(int inputSize, int hiddenSize, int outputSize, double lr) {
        this.learningRate = lr;
        this.layers = new Layer[2];
        
        // Capa Oculta (Hidden Layer)
        this.layers[0] = new Layer(inputSize, hiddenSize); 
        
        // Capa de Salida (Output Layer)
        this.layers[1] = new Layer(hiddenSize, outputSize); 
    }

    // FASE 1: Propagación Adelante (Ejecución en Secuencia)
    public double[] forward(double[] inputs) {
        double[] current = inputs;
        // La salida de una capa es la entrada de la siguiente
        for (Layer layer : layers) {
            current = layer.forward(current);
        }
        return current;
    }

    // ==========================================================
    // Ciclo de Entrenamiento
    // ==========================================================
    public void train(double[] inputs, double[] trueLabels) {
        
        // FASE 1: Obtener Predicción
        double[] predictions = forward(inputs);
        
        // FASE 2: Calcular el Gradiente Inicial de la Pérdida (MSE)
        // dLoss/dPred = 2 * (ŷ - y)
        double[] dLoss_dOutput = new double[predictions.length];
        for (int i = 0; i < predictions.length; i++) {
            dLoss_dOutput[i] = 2 * (predictions[i] - trueLabels[i]);
        }
        
        // FASE 3 & 4: Retropropagación y Actualización
        double[] currentGradient = dLoss_dOutput;
        
        // Iterar hacia atrás a través de las capas
        for (int i = layers.length - 1; i >= 0; i--) {
            // La capa calcula y actualiza sus propios pesos (FASE 4), 
            // y devuelve el gradiente necesario para la capa anterior (FASE 3)
            currentGradient = layers[i].backward(currentGradient, learningRate);
        }
    }

    public static void main(String[] args) {
        
        // 1. INICIALIZACIÓN
        int numInputs = 2;
        int hiddenNeurons = 3; // Añadimos 3 neuronas en una capa oculta
        int outputNeurons = 1; 
        double lr = 0.05;

        NeuralNetwork network = new NeuralNetwork(numInputs, hiddenNeurons, outputNeurons, lr); 
        
        // Conjunto de datos XOR (es un problema no-lineal que requiere la capa oculta)
        double[][] inputs = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
        double[][] labels = {{0.0}, {1.0}, {1.0}, {0.0}}; // XOR: (1, 1) = 0.0

        int epochs = 10000;
        
        System.out.println("Red con 2 entradas -> 3 neuronas ocultas -> 1 salida.");
        System.out.println("------------------------------------------");

        // 2. ENTRENAMIENTO ITERATIVO (Aplicando las 4 Fases en cada ciclo)
        for (int epoch = 0; epoch < epochs; epoch++) {
            double totalLoss = 0;
            
            for (int i = 0; i < inputs.length; i++) {
                // Ejecuta las Fases 1, 2, 3 y 4
                network.train(inputs[i], labels[i]);
                
                // Recalculamos la pérdida actual solo para monitoreo
                double pred = network.forward(inputs[i])[0];
                totalLoss += Math.pow(pred - labels[i][0], 2);
            }

            if (epoch % 1000 == 0) {
                System.out.printf("Epoch %d: Pérdida Promedio = %.6f\n", epoch, totalLoss / inputs.length);
            }
        }

        // 3. EVALUACIÓN FINAL
        System.out.println("------------------------------------------");
        System.out.println("Entrenamiento Finalizado después de " + epochs + " epochs.");

        System.out.println("\n--- Pruebas (Fase 1) ---");
        for (int i = 0; i < inputs.length; i++) {
            double pred = network.forward(inputs[i])[0];
            System.out.printf("Input: %s -> Predicción: %.4f (Real: %.1f)\n", 
                              Arrays.toString(inputs[i]), pred, labels[i][0]);
        }
    }
}