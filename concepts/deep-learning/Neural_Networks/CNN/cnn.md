# Convolutional Neural Networks (CNNs): Mechanics, Math, and CIFAR-10 Walkthrough

A **Convolutional Neural Network (CNN)** is a neural network built to process grid-structured data (such as images) by applying small learnable filters across local regions rather than connecting every input number to every output neuron.



## 1. Essential Terms (Beginner Background Unless Marked)

* **Pixel & Channel:** Numbers representing brightness at a grid position. RGB has 3 channels (Red, Green, Blue).
* **Tensor:** Multi-dimensional array. A CIFAR-10 image has shape `(32, 32, 3)` (height, width, channels).
* **Dot Product:** Element-wise multiplication followed by summation: `sum(a_i * b_i)`.
* **Kernel / Filter:** A small weight tensor (e.g., `3 × 3 × C_in`) that computes one feature map.
* **ReLU:** `ReLU(x) = max(0, x)` — removes negative activations to introduce non-linearity.
* **Softmax & Cross-Entropy:** Softmax maps raw class logits to probabilities summing to `1`; cross-entropy penalizes low probability on the true class.

---

## 2. Core Layer Mechanics

### 1. Convolutional Layer (`CONV`)
1. Takes an input volume of shape `(H, W, C_in)`.
2. Slides `C_out` filters across `(H, W)`. Each filter spans all `C_in` input channels.
3. Outputs `(H_out, W_out, C_out)`.

#### Key Hyperparameters (Not Standalone Layers): Padding & Stride
Padding (`P`) and stride (`S`) are **configuration settings (hyperparameters)** inside `CONV` or `POOL` layers, not standalone layers:
* **Padding (`P`):** Zero border around `(H, W)` to control output size and keep edge information.
* **Stride (`S`):** Step size between filter placements.

$$\text{Out} = \left\lfloor \frac{\text{In} - F + 2P}{S} \right\rfloor + 1$$

* **In** (Input size): The height or width of the input grid (for example, `32` for a `32 × 32` CIFAR-10 image).
* **F** (Filter / Kernel size): The height or width of the sliding filter (for example, `3` for a `3 × 3` filter).
* **P** (Padding): How many border pixels (usually zeros) are added to **each side** of the input. Because both sides of the axis are padded (top + bottom, or left + right), total added length is `2P`.
* **S** (Stride): How many pixels the filter jumps from one position to the next (for example, `S = 1` moves one pixel at a time).
* **`+ 1`**: Counts the starting filter placement itself before adding the remaining shifts.

**Quick Example:** For `In = 32`, `F = 3`, `P = 1`, `S = 1`:

`Out = floor((32 - 3 + 2 * 1) / 1) + 1 = floor(31) + 1 = 32`

### 2. Normalization Layer (`BatchNorm` / `GroupNorm` / `LayerNorm`)
* Rescales and recenters activations so numbers flowing through the network stay in a healthy, consistent range, stabilizing training and helping deeper CNNs converge faster.
* Typically placed right after `CONV` and before `ReLU` (`CONV -> BatchNorm -> ReLU`).
* **Output shape:** Unchanged — keeps `(H, W, C)` identical.
* **Learnable parameters:** In `BatchNorm`, adds `2` parameters per channel (`γ` scale and `β` shift), e.g., `16 × 2 = 32` parameters for a `16`-channel layer.
* **Note:** Omitted from the Section 4 walkthrough table below to keep the beginner shape and parameter-count math simple.

### 3. Pooling Layer (`POOL`)
* **Max Pooling** (typically `2 × 2`, `S = 2`) keeps the maximum value in each window, reducing `H` and `W` while keeping `C` unchanged.

### 4. Fully Connected Layer (`FC`)
* Flattens the final 3D feature volume into a 1D vector and computes linear scores (`logits`) for each target class.

---

## 3. How to Choose CNN Hyperparameters (And Their Typical Values)

In a CNN, **parameters** (weights and biases) are learned automatically during training. **Hyperparameters** are the design choices you pick before training starts. Below are the standard starting values and rules of thumb used in practice :

| Hyperparameter | Common Starting Values | How to Choose It / Why |
| :--- | :--- | :--- |
| **Filter / Kernel Size (`F`)** | **`3 × 3`** (most common), `5 × 5`, `1 × 1` | Small `3 × 3` filters stacked across layers capture the same area as a larger filter with fewer weights and more non-linearity (`ReLU`). Use `1 × 1` only to mix channels or change depth. |
| **Number of Filters (`C_out`)** | Powers of 2: **`16 → 32 → 64 → 128 → 256`** | Start small (e.g., `16` or `32`) for low-level edges, and **double the count** each time you shrink height and width with pooling. This preserves capacity as spatial detail drops. |
| **Stride (`S`)** | **`1`** for `CONV`; **`2`** for `POOL` | Use `S = 1` in `CONV` layers so you do not skip fine spatial details. Use `S = 2` when you intentionally want to halve height and width. |
| **Padding (`P`)** | **`P = (F - 1) / 2`** ("Same" padding) | For `3 × 3` with `S = 1`, set **`P = 1`**. This keeps height and width unchanged after `CONV`, preventing the image from shrinking too quickly in deep networks. |
| **Pooling Window (`POOL`)** | **`2 × 2` MaxPool, `S = 2`** | Halves height and width in a clean, predictable way without adding trainable weights. |
| **Activation Function** | **`ReLU`** (`max(0, x)`) | Standard default after every `CONV` layer; fast to compute and helps gradients flow during training. |
| **Learning Rate** *(training)* | **`1e-3` (`0.001`)** with Adam; **`1e-2`** with SGD | Controls how big each weight update step is. If loss explodes or bounces wildly, lower it (e.g., `1e-4`); if training is painfully slow, raise it slightly. |
| **Batch Size** *(training)* | **`32`, `64`, or `128`** | Larger batches train faster on GPUs; smaller batches use less memory and often generalize slightly better. |

### Practical Rule of Thumb When Building Your First CNN
1. Start with a simple baseline: **`CONV(3×3, P=1, S=1) → ReLU → MaxPool(2×2, S=2)`** repeated 2–3 times.
2. Double the filter count after each pool (`16 → 32 → 64` for small `32 × 32` images like CIFAR-10).
3. Flatten the output and connect it to a small `FC` layer matching your number of classes (`10` for CIFAR-10).
4. Adjust **learning rate** first if training fails to converge, then adjust **number of filters / layers** if the model is underfitting or overfitting.



## 4. End-to-End CIFAR-10 Forward Pass (Truck)

```text
(32,32,3) --[CONV1 3x3, P=1, S=1, 16ch]--> [BatchNorm1] --> [ReLU] --> (32,32,16)
          --[MaxPool 2x2, S=2]------------------------------------------> (16,16,16)
          --[CONV2 3x3, P=1, S=1, 32ch]--> [BatchNorm2] --> [ReLU] --> (16,16,32)
          --[MaxPool 2x2, S=2]------------------------------------------> (8,8,32)
          --[Flatten]---------------------------------------------------> (2048,)
          --[FC 2048->10 + Softmax]-------------------------------------> (10,)
```

### Filter Bank & Output Volume in `CONV1`

In `CONV1`, the output depth (`16`) is a **design choice (hyperparameter)** set when defining the layer—meaning we choose to run **16 separate filters** in parallel over the input image.

* **1 filter** has shape `(3, 3, 3)` so it spans all 3 RGB input channels at once. Sliding it across the `(32, 32, 3)` truck image produces **1** feature map of shape `(32, 32)`.
* **16 filters** each learn a different visual pattern (for example, vertical edges, horizontal edges, or color boundaries), producing **16** separate feature maps of shape `(32, 32)`.
* Stacking those 16 feature maps along the channel axis gives the resulting volume **`(32, 32, 16)`**.

| Layer | Shape Formula Check | Output Shape | Parameter Count (Weights + Bias / Scale + Shift) |
| :--- | :--- | :--- | :--- |
| Input | CIFAR-10 RGB | `(32, 32, 3)` | `0` |
| `CONV1` | `(32 - 3 + 2)/1 + 1 = 32` | `(32, 32, 16)` | `(3×3×3 + 1) × 16 = 448` |
| `BatchNorm1 + ReLU` | Unchanged | `(32, 32, 16)` | `2 × 16 = 32` *(ReLU: 0)* |
| `POOL1` | `(32 - 2)/2 + 1 = 16` | `(16, 16, 16)` | `0` |
| `CONV2` | `(16 - 3 + 2)/1 + 1 = 16` | `(16, 16, 32)` | `(3×3×16 + 1) × 32 = 4,640` |
| `BatchNorm2 + ReLU` | Unchanged | `(16, 16, 32)` | `2 × 32 = 64` *(ReLU: 0)* |
| `POOL2` | `(16 - 2)/2 + 1 = 8` | `(8, 8, 32)` | `0` |
| `Flatten` | `8 × 8 × 32` | `(2048,)` | `0` |
| `FC + Softmax` | `2048 → 10` | `(10,)` | `2048 × 10 + 10 = 20,490` |


### Final Output Vector (Example)

![Basic CNN Architecture](https://raw.githubusercontent.com/MariyaJoseChirathalakkel/learning-notes/main/assets/cnn-architecture.jpeg)

* `truck`: **0.84** (predicted class)
* `automobile`: **0.11**
* `ship`: **0.02**
* Remaining 7 classes (`airplane, bird, cat, deer, dog, frog, horse`): **0.03** combined


#### Note : Concrete Convolution Math Dot Product


Input patch (`4 × 4`, 1 channel) with `3 × 3` filter, `P = 0`, `S = 1`:

```text
Input (4x4)            Filter (3x3)           Output (2x2)
[ 10, 10,  0,  0 ]     [  1,  0, -1 ]         [ 30,  30 ]
[ 10, 10,  0,  0 ]  *  [  1,  0, -1 ]    =    [ 20,  20 ]
[ 10, 10,  0,  0 ]     [  1,  0, -1 ]
[  0,  0,  0,  0 ]
```

* Top-left `(0, 0)`: `(10×1 + 10×0 + 0×-1) + (10×1 + 10×0 + 0×-1) + (10×1 + 10×0 + 0×-1) = 30`
* Top-right `(0, 1)`: `(10×1 + 0×0 + 0×-1) + (10×1 + 0×0 + 0×-1) + (10×1 + 0×0 + 0×-1) = 30`
* Bottom-left `(1, 0)`: `(10×1 + 10×0 + 0×-1) + (10×1 + 10×0 + 0×-1) + (0×1 + 0×0 + 0×-1) = 20`
* Bottom-right `(1, 1)`: `(10×1 + 0×0 + 0×-1) + (10×1 + 0×0 + 0×-1) + (0×1 + 0×0 + 0×-1) = 20`






## References & Attribution
* **[Ref 1] CS231n: Convolutional Neural Networks** — `https://cs231n.github.io/convolutional-networks/` (3D volumes, `CONV` / `POOL` / `FC` structure).
* **[Ref 2] D2L, Chapter 6: Convolutional Neural Networks** — `https://d2l.ai/chapter_convolutional-neural-networks/` (cross-correlation, padding, stride, multi-channel math).
* **[Ref 3] CIFAR-10 Dataset** — `32 × 32` RGB images, 10 classes.
* **[Beginner Background]** — Terms/mechanics assumed from basic math or training fundamentals when not detailed in `[Ref 1]` or `[Ref 2]`.
* **[Making notes using gemni]** - https://share.gemini.google/MpApsaHJ6l8n

---