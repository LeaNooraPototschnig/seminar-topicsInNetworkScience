# Methods 

## Datasets and Preprocessing 

The two models were trained and evaluated on two datasets. The MNIST dataset (LeCun et al., 1998) compromises 60,000 training and 10,000 test images of handwritten digits. These images were coverted into fload-point format and normalized, after which there were encoded into spike trains with a fixed temporal window of 25 time steps. The other dataset is the neuromporhic MNIST dataset (Orchard et al., 2015). This dataset contains event-based recordings of handwritten digits, that were captured using a Dynamic Vision Sensor. The events are aggregated into frames using the Tonic library with frame-based transformation (n_time_bins = 25, denoise filter = 10000 µs), so that the models ability to exploit inherent temporal dynamics can be evaluated. 

## Encoding Schemes

Each model uses a distinct encoding scheme. The first model, representing the integration paradigm, uses rate coding. This scheme is implemented with `snntorch.spikegen.rate()`. In contrast, the propagation paradigm, uses TTFS coding, implemented with `snntorch.spikegen.latency()`. 

## Neural Models and Architecture 

### Integration Paradigm: Liquid State Machine (LSM)

The LSM is a recurrent reservoir computing architecure composed of three layers. The first one is the input layer, a fully-connected linear layer, which projects a flattened 784-dimensional input (28x28 pixels) to a 500-dimensional reservoir. The recurrent reservoir consists of recurrent LIF neurons (with leak rate of 0.9) with all-to-all recurrent connectivity (snn.RLeaky). After the reservoir, a readout layer is implemented, which is a linear classifier that uses the final membrane potential of the neurons in the reservoir and has 10 output classes (for the digits 0 to 9). 

### Propagation Paradigm: Feedforward Synfire Chain

The feedforward architecuture consits of two layers of LIF neurons (snn.Leaky). The hidden layer that consits of 500 neurons with a leak rate of 0.99, where as the output layer does the classification (in 10 output classes) based on final membrane potentials of the hidden neurons. 

## Training 

Both models were trained with different training strategies. The LSM is trained with frozen reservoir weights (requires_grad = False), therefore only the linear readout is optimized. In contrast, the feedforward network uses backpropagation with fast sigmoid as the surrogate gradient. Both training algorithm use cross-entropy loss and Adam for optimization (with learning rate = 1e-3), as well as 10 epochs with a batch size of 64. 

## Evaluation Metrics

The models were evaluated based on accuracy, energy efficency and robustness. The accuracy is computed as the proportion of correctly classified samples on the test set. In addition, the model was further evaluated with accuracy as a function, which allows comparison of decision latency. The energy efficiency of the models were analyzed by computing the average number of spikes used for each classification. Lastly, the models evaluated based on noise robustness. For this, gaussian noise was added to the MNIST dataset. This is done by first adding zero-mean gaussian noise to pixel values. Furthermore, the noisy pixels were encoded with the respective encoding schemes. The training and evaluation steps were repeated with increasing noise levels (a std of 0.0, 0.1, 0.2, 0.3)




