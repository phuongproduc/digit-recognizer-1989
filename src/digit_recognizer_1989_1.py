import gzip
import math
import random
import struct


# ============================================================
#  1989-STYLE HANDWRITTEN DIGIT RECOGNIZER
#  Author Phuongproduc
#  - No AI libraries
#  - No pretrained models
#  - Manual preprocessing + constrained convnet
#  - Old-school tanh + average subsampling + SGD
# ============================================================


# ----------------------------
# Utility math
# ----------------------------
def tanh(x):
    return math.tanh(x)


def dtanh_from_output(y):
    return 1.0 - y * y


def argmax(arr):
    best_i = 0
    best_v = arr[0]
    for i in range(1, len(arr)):
        if arr[i] > best_v:
            best_v = arr[i]
            best_i = i
    return best_i


def softmax(logits):
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [v / s for v in exps]


def zeros_1d(n):
    return [0.0 for _ in range(n)]


def zeros_2d(h, w):
    return [[0.0 for _ in range(w)] for _ in range(h)]


def zeros_3d(c, h, w):
    return [[[0.0 for _ in range(w)] for _ in range(h)] for _ in range(c)]


def rand_weight(scale=0.1):
    return (random.random() * 2.0 - 1.0) * scale


# ----------------------------
# MNIST loader from raw gzip idx files
# ----------------------------
def load_mnist_images(filename):
    with gzip.open(filename, 'rb') as f:
        magic, num, rows, cols = struct.unpack('>IIII', f.read(16))
        if magic != 2051:
            raise ValueError('Invalid MNIST image file: ' + filename)
        images = []
        for _ in range(num):
            raw = list(f.read(rows * cols))
            img = []
            k = 0
            for r in range(rows):
                row = []
                for c in range(cols):
                    row.append(raw[k] / 255.0)
                    k += 1
                img.append(row)
            images.append(img)
        return images


def load_mnist_labels(filename):
    with gzip.open(filename, 'rb') as f:
        magic, num = struct.unpack('>II', f.read(8))
        if magic != 2049:
            raise ValueError('Invalid MNIST label file: ' + filename)
        return list(f.read(num))


# ----------------------------
# Image preprocessing (classic style)
# MNIST is already centered/size-normalized,
# but we still do a clean pipeline.
# ----------------------------
def invert_if_needed(img28):
    # MNIST usually has background near 0 and strokes near 1.
    # Keep as is. This function is here for real-world images later.
    return img28


def threshold_image(img, thr=0.15):
    h = len(img)
    w = len(img[0])
    out = zeros_2d(h, w)
    for i in range(h):
        for j in range(w):
            out[i][j] = 1.0 if img[i][j] >= thr else 0.0
    return out


def find_bounding_box(bin_img):
    h = len(bin_img)
    w = len(bin_img[0])
    top = h
    left = w
    bottom = -1
    right = -1
    for i in range(h):
        for j in range(w):
            if bin_img[i][j] > 0.0:
                if i < top:
                    top = i
                if i > bottom:
                    bottom = i
                if j < left:
                    left = j
                if j > right:
                    right = j
    if bottom == -1:
        return 0, h - 1, 0, w - 1
    return top, bottom, left, right


def crop_image(img, top, bottom, left, right):
    out = []
    for i in range(top, bottom + 1):
        row = []
        for j in range(left, right + 1):
            row.append(img[i][j])
        out.append(row)
    return out


def resize_bilinear(img, new_h, new_w):
    old_h = len(img)
    old_w = len(img[0])
    out = zeros_2d(new_h, new_w)
    if old_h == 0 or old_w == 0:
        return out
    for i in range(new_h):
        src_y = (i + 0.5) * old_h / new_h - 0.5
        y0 = int(math.floor(src_y))
        y1 = y0 + 1
        ty = src_y - y0
        if y0 < 0:
            y0 = 0
        if y1 >= old_h:
            y1 = old_h - 1
        for j in range(new_w):
            src_x = (j + 0.5) * old_w / new_w - 0.5
            x0 = int(math.floor(src_x))
            x1 = x0 + 1
            tx = src_x - x0
            if x0 < 0:
                x0 = 0
            if x1 >= old_w:
                x1 = old_w - 1

            v00 = img[y0][x0]
            v01 = img[y0][x1]
            v10 = img[y1][x0]
            v11 = img[y1][x1]

            v0 = v00 * (1.0 - tx) + v01 * tx
            v1 = v10 * (1.0 - tx) + v11 * tx
            out[i][j] = v0 * (1.0 - ty) + v1 * ty
    return out
    for i in range(new_h):
        src_i = int(i * old_h / new_h)
        if src_i >= old_h:
            src_i = old_h - 1
        for j in range(new_w):
            src_j = int(j * old_w / new_w)
            if src_j >= old_w:
                src_j = old_w - 1
            out[i][j] = img[src_i][src_j]
    return out


def image_moments(img):
    h = len(img)
    w = len(img[0])
    m00 = 0.0
    m10 = 0.0
    m01 = 0.0
    for i in range(h):
        for j in range(w):
            v = img[i][j]
            m00 += v
            m10 += j * v
            m01 += i * v
    if m00 == 0.0:
        cx = (w - 1) / 2.0
        cy = (h - 1) / 2.0
    else:
        cx = m10 / m00
        cy = m01 / m00

    mu11 = 0.0
    mu02 = 0.0
    for i in range(h):
        for j in range(w):
            v = img[i][j]
            dx = j - cx
            dy = i - cy
            mu11 += dx * dy * v
            mu02 += dy * dy * v
    return cx, cy, mu11, mu02


def deskew_image(img):
    # Very classic lightweight deskew using central moments.
    h = len(img)
    w = len(img[0])
    cx, cy, mu11, mu02 = image_moments(img)
    if abs(mu02) < 1e-8:
        return img
    alpha = mu11 / mu02
    out = zeros_2d(h, w)
    center_x = (w - 1) / 2.0

    for i in range(h):
        shift = alpha * (i - cy)
        for j in range(w):
            src_x = j - shift
            x0 = int(math.floor(src_x))
            x1 = x0 + 1
            if 0 <= x0 < w:
                v0 = img[i][x0]
            else:
                v0 = 0.0
            if 0 <= x1 < w:
                v1 = img[i][x1]
            else:
                v1 = 0.0
            t = src_x - x0
            out[i][j] = v0 * (1.0 - t) + v1 * t
    return out


def paste_center(img, canvas_h, canvas_w):
    out = zeros_2d(canvas_h, canvas_w)
    h = len(img)
    w = len(img[0])
    off_i = (canvas_h - h) // 2
    off_j = (canvas_w - w) // 2
    for i in range(h):
        for j in range(w):
            ii = i + off_i
            jj = j + off_j
            if 0 <= ii < canvas_h and 0 <= jj < canvas_w:
                out[ii][jj] = img[i][j]
    return out


def center_by_centroid(img, canvas_h, canvas_w):
    out = zeros_2d(canvas_h, canvas_w)
    cx, cy, _, _ = image_moments(img)
    target_x = (canvas_w - 1) / 2.0
    target_y = (canvas_h - 1) / 2.0
    dx = int(round(target_x - cx))
    dy = int(round(target_y - cy))
    h = len(img)
    w = len(img[0])
    for i in range(h):
        for j in range(w):
            ni = i + dy
            nj = j + dx
            if 0 <= ni < canvas_h and 0 <= nj < canvas_w:
                out[ni][nj] = img[i][j]
    return out


def preprocess_to_20x20(img28):
    img = invert_if_needed(img28)
    bin_img = threshold_image(img, thr=0.10)
    top, bottom, left, right = find_bounding_box(bin_img)
    cropped = crop_image(img, top, bottom, left, right)

    ch = len(cropped)
    cw = len(cropped[0])
    if ch <= 0 or cw <= 0:
        return zeros_2d(20, 20)

    # scale to fit 16x16 while preserving aspect ratio
    if ch > cw:
        new_h = 16
        new_w = max(1, int(round(cw * 16.0 / ch)))
    else:
        new_w = 16
        new_h = max(1, int(round(ch * 16.0 / cw)))

    small = resize_bilinear(cropped, new_h, new_w)
    small = deskew_image(small)
    canvas = paste_center(small, 20, 20)
    canvas = center_by_centroid(canvas, 20, 20)
    return canvas


# ----------------------------
# Layers
# ----------------------------
class ConvLayer:
    def __init__(self, in_channels, out_channels, kernel_size, scale=0.05, momentum=0.9):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

        self.W = []
        for oc in range(out_channels):
            oc_kernels = []
            for ic in range(in_channels):
                k = zeros_2d(kernel_size, kernel_size)
                for i in range(kernel_size):
                    for j in range(kernel_size):
                        k[i][j] = rand_weight(scale)
                oc_kernels.append(k)
            self.W.append(oc_kernels)

        self.b = [0.0 for _ in range(out_channels)]
        self.momentum = momentum

        self.vel_W = []
        for oc in range(out_channels):
            oc_vel = []
            for ic in range(in_channels):
                oc_vel.append(zeros_2d(kernel_size, kernel_size))
            self.vel_W.append(oc_vel)

        self.vel_b = [0.0 for _ in range(out_channels)]

        self.last_input = None
        self.last_output = None

    def forward(self, x):
        # x shape: [C][H][W]
        self.last_input = x
        in_c = len(x)
        in_h = len(x[0])
        in_w = len(x[0][0])
        k = self.kernel_size
        out_h = in_h - k + 1
        out_w = in_w - k + 1
        y = zeros_3d(self.out_channels, out_h, out_w)

        for oc in range(self.out_channels):
            for i in range(out_h):
                for j in range(out_w):
                    s = self.b[oc]
                    for ic in range(in_c):
                        for u in range(k):
                            for v in range(k):
                                s += self.W[oc][ic][u][v] * x[ic][i + u][j + v]
                    y[oc][i][j] = tanh(s)

        self.last_output = y
        return y

    def backward(self, grad_out, lr):
        # grad_out is dL/d(output_of_this_layer), same shape as last_output
        x = self.last_input
        y = self.last_output
        in_c = len(x)
        in_h = len(x[0])
        in_w = len(x[0][0])
        out_h = len(y[0])
        out_w = len(y[0][0])
        k = self.kernel_size

        delta = zeros_3d(self.out_channels, out_h, out_w)
        for oc in range(self.out_channels):
            for i in range(out_h):
                for j in range(out_w):
                    delta[oc][i][j] = grad_out[oc][i][j] * dtanh_from_output(y[oc][i][j])

        grad_x = zeros_3d(in_c, in_h, in_w)
        grad_W = []
        for oc in range(self.out_channels):
            oc_grad = []
            for ic in range(in_c):
                oc_grad.append(zeros_2d(k, k))
            grad_W.append(oc_grad)
        grad_b = [0.0 for _ in range(self.out_channels)]

        for oc in range(self.out_channels):
            for i in range(out_h):
                for j in range(out_w):
                    d = delta[oc][i][j]
                    grad_b[oc] += d
                    for ic in range(in_c):
                        for u in range(k):
                            for v in range(k):
                                grad_W[oc][ic][u][v] += d * x[ic][i + u][j + v]
                                grad_x[ic][i + u][j + v] += d * self.W[oc][ic][u][v]

        for oc in range(self.out_channels):
            self.vel_b[oc] = self.momentum * self.vel_b[oc] - lr * grad_b[oc]
            self.b[oc] += self.vel_b[oc]
            for ic in range(in_c):
                for u in range(k):
                    for v in range(k):
                        self.vel_W[oc][ic][u][v] = self.momentum * self.vel_W[oc][ic][u][v] - lr * grad_W[oc][ic][u][v]
                        self.W[oc][ic][u][v] += self.vel_W[oc][ic][u][v]

        return grad_x


class AvgSubsampleLayer:
    def __init__(self, channels, factor=2, scale=0.05, momentum=0.9):
        self.channels = channels
        self.factor = factor
        # classic trainable subsampling coefficients, old-school style
        self.a = [1.0 + rand_weight(scale) for _ in range(channels)]
        self.b = [rand_weight(scale) for _ in range(channels)]
        self.last_input = None
        self.last_output = None
        self.momentum = momentum
        self.vel_a = [0.0 for _ in range(channels)]
        self.vel_b = [0.0 for _ in range(channels)]

    def forward(self, x):
        # x shape [C][H][W]
        self.last_input = x
        c = len(x)
        h = len(x[0])
        w = len(x[0][0])
        f = self.factor
        out_h = h // f
        out_w = w // f
        y = zeros_3d(c, out_h, out_w)

        for ch in range(c):
            for i in range(out_h):
                for j in range(out_w):
                    s = 0.0
                    for u in range(f):
                        for v in range(f):
                            s += x[ch][i * f + u][j * f + v]
                    s /= (f * f)
                    y[ch][i][j] = tanh(self.a[ch] * s + self.b[ch])

        self.last_output = y
        return y

    def backward(self, grad_out, lr):
        x = self.last_input
        y = self.last_output
        c = len(x)
        h = len(x[0])
        w = len(x[0][0])
        f = self.factor
        out_h = len(y[0])
        out_w = len(y[0][0])

        grad_x = zeros_3d(c, h, w)
        grad_a = [0.0 for _ in range(c)]
        grad_b = [0.0 for _ in range(c)]

        for ch in range(c):
            for i in range(out_h):
                for j in range(out_w):
                    # local average before tanh
                    s = 0.0
                    for u in range(f):
                        for v in range(f):
                            s += x[ch][i * f + u][j * f + v]
                    s /= (f * f)

                    d = grad_out[ch][i][j] * dtanh_from_output(y[ch][i][j])
                    grad_a[ch] += d * s
                    grad_b[ch] += d

                    shared = d * self.a[ch] / (f * f)
                    for u in range(f):
                        for v in range(f):
                            grad_x[ch][i * f + u][j * f + v] += shared

        for ch in range(c):
            self.vel_a[ch] = self.momentum * self.vel_a[ch] - lr * grad_a[ch]
            self.vel_b[ch] = self.momentum * self.vel_b[ch] - lr * grad_b[ch]
            self.a[ch] += self.vel_a[ch]
            self.b[ch] += self.vel_b[ch]

        return grad_x


class FCLayer:
    def __init__(self, in_size, out_size, use_tanh=True, scale=0.05, momentum=0.9):
        self.in_size = in_size
        self.out_size = out_size
        self.use_tanh = use_tanh
        self.W = []
        for o in range(out_size):
            row = []
            for i in range(in_size):
                row.append(rand_weight(scale))
            self.W.append(row)
        self.b = [0.0 for _ in range(out_size)]
        self.last_input = None
        self.last_output = None
        self.momentum = momentum
        self.vel_W = []
        for o in range(out_size):
            self.vel_W.append([0.0 for _ in range(in_size)])
        self.vel_b = [0.0 for _ in range(out_size)]

    def forward(self, x):
        self.last_input = x[:]
        y = [0.0 for _ in range(self.out_size)]
        for o in range(self.out_size):
            s = self.b[o]
            for i in range(self.in_size):
                s += self.W[o][i] * x[i]
            if self.use_tanh:
                y[o] = tanh(s)
            else:
                y[o] = s
        self.last_output = y
        return y

    def backward(self, grad_out, lr):
        y = self.last_output
        x = self.last_input

        delta = [0.0 for _ in range(self.out_size)]
        for o in range(self.out_size):
            if self.use_tanh:
                delta[o] = grad_out[o] * dtanh_from_output(y[o])
            else:
                delta[o] = grad_out[o]

        grad_x = [0.0 for _ in range(self.in_size)]
        for o in range(self.out_size):
            for i in range(self.in_size):
                grad_x[i] += delta[o] * self.W[o][i]

        for o in range(self.out_size):
            self.vel_b[o] = self.momentum * self.vel_b[o] - lr * delta[o]
            self.b[o] += self.vel_b[o]
            for i in range(self.in_size):
                grad = delta[o] * x[i]
                self.vel_W[o][i] = self.momentum * self.vel_W[o][i] - lr * grad
                self.W[o][i] += self.vel_W[o][i]

        return grad_x


# ----------------------------
# Model
# ----------------------------
class LeCun1989StyleNet:
    def __init__(self):
        # Input: 1 x 20 x 20
        # Conv1 5x5 -> 10 x 16 x 16
        # Sub1 2x2 -> 10 x 8 x 8
        # Conv2 3x3 -> 24 x 6 x 6
        # Sub2 2x2 -> 24 x 3 x 3
        # Flatten 216
        # FC 96 -> 10
        self.conv1 = ConvLayer(1, 10, 5, scale=0.03, momentum=0.9)
        self.sub1 = AvgSubsampleLayer(10, factor=2, scale=0.03, momentum=0.9)
        self.conv2 = ConvLayer(10, 24, 3, scale=0.03, momentum=0.9)
        self.sub2 = AvgSubsampleLayer(24, factor=2, scale=0.03, momentum=0.9)
        self.fc1 = FCLayer(24 * 3 * 3, 96, use_tanh=True, scale=0.03, momentum=0.9)
        self.fc2 = FCLayer(96, 10, use_tanh=False, scale=0.03, momentum=0.9)

    def forward(self, img2d):
        x = [img2d]  # 1 x H x W
        z1 = self.conv1.forward(x)
        z2 = self.sub1.forward(z1)
        z3 = self.conv2.forward(z2)
        z4 = self.sub2.forward(z3)

        flat = []
        for c in range(len(z4)):
            for i in range(len(z4[c])):
                for j in range(len(z4[c][i])):
                    flat.append(z4[c][i][j])

        h = self.fc1.forward(flat)
        out = self.fc2.forward(h)
        return out

    def train_one(self, img2d, label, lr=0.01):
        logits = self.forward(img2d)
        probs = softmax(logits)

        eps = 1e-12
        loss = -math.log(probs[label] + eps)
        grad_out = probs[:]
        grad_out[label] -= 1.0

        grad_fc1 = self.fc2.backward(grad_out, lr)
        grad_flat = self.fc1.backward(grad_fc1, lr)

        grad_sub2 = zeros_3d(24, 3, 3)
        idx = 0
        for c in range(24):
            for i in range(3):
                for j in range(3):
                    grad_sub2[c][i][j] = grad_flat[idx]
                    idx += 1

        grad_conv2 = self.sub2.backward(grad_sub2, lr)
        grad_sub1 = self.conv2.backward(grad_conv2, lr)
        grad_conv1 = self.sub1.backward(grad_sub1, lr)
        _ = self.conv1.backward(grad_conv1, lr)

        return loss

    def predict(self, img2d):
        logits = self.forward(img2d)
        return argmax(logits)


# ----------------------------
# Training and evaluation
# ----------------------------
def preprocess_dataset(images, limit=None):
    n = len(images) if limit is None else min(len(images), limit)
    out = []
    for i in range(n):
        if (i + 1) % 5000 == 0:
            print('Preprocessing', i + 1, '/', n)
        out.append(preprocess_to_20x20(images[i]))
    return out
def copy_2d(img):
    h = len(img)
    w = len(img[0])
    out = zeros_2d(h, w)
    for i in range(h):
        for j in range(w):
            out[i][j] = img[i][j]
    return out


def maybe_blur(img, p=0.25):
    if random.random() >= p:
        return copy_2d(img)

    h = len(img)
    w = len(img[0])
    out = zeros_2d(h, w)

    for i in range(h):
        for j in range(w):
            s = 0.0
            c = 0
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    ni = i + di
                    nj = j + dj
                    if 0 <= ni < h and 0 <= nj < w:
                        s += img[ni][nj]
                        c += 1
            out[i][j] = s / c
    return out


def augment_image(img):
    out = random_shift(img, max_shift=2)
    out = maybe_blur(out, p=0.20)
    return out

def random_shift(img, max_shift=2):
    h = len(img)
    w = len(img[0])
    dx = random.randint(-max_shift, max_shift)
    dy = random.randint(-max_shift, max_shift)
    out = zeros_2d(h, w)
    for i in range(h):
        for j in range(w):
            ni = i + dy
            nj = j + dx
            if 0 <= ni < h and 0 <= nj < w:
                out[ni][nj] = img[i][j]
    return out


def evaluate(model, X, Y, limit=None):
    n = len(X) if limit is None else min(len(X), limit)
    correct = 0
    for i in range(n):
        pred = model.predict(X[i])
        if pred == Y[i]:
            correct += 1
    return correct / n


def confusion_matrix(model, X, Y, limit=None):
    n = len(X) if limit is None else min(len(X), limit)
    M = [[0 for _ in range(10)] for _ in range(10)]
    for i in range(n):
        pred = model.predict(X[i])
        truth = Y[i]
        M[truth][pred] += 1
    return M


def print_confusion_matrix(M):
    print('Confusion matrix (rows=true, cols=pred):')
    for r in range(10):
        print(' '.join('{:4d}'.format(M[r][c]) for c in range(10)))


def train(model, X_train, Y_train, X_test, Y_test,
          epochs=10, lr=0.01, train_limit=None, eval_train_limit=2000, eval_test_limit=2000):
    n = len(X_train) if train_limit is None else min(len(X_train), train_limit)
    indices = list(range(n))
    current_lr = lr
    best_test_acc = 0.0

    for epoch in range(epochs):
        if epoch > 0 and epoch % 6 == 0:
            current_lr *= 0.5
            print('Learning rate decayed to', current_lr)

        random.shuffle(indices)
        total_loss = 0.0

    for epoch in range(epochs):
        random.shuffle(indices)
        total_loss = 0.0

        for step, idx in enumerate(indices):
            aug = random_shift(X_train[idx], max_shift=1)
            loss = model.train_one(aug, Y_train[idx], lr=current_lr)
            total_loss += loss

            if (step + 1) % 1000 == 0:
                print('Epoch', epoch + 1, 'step', step + 1, 'avg_loss', round(total_loss / (step + 1), 6), 'lr',
                      current_lr)

        avg_loss = total_loss / n
        train_acc = evaluate(model, X_train, Y_train, limit=eval_train_limit)
        test_acc = evaluate(model, X_test, Y_test, limit=eval_test_limit)

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            save_model(model, 'digit_1989_best_model.txt')
            print('Saved best model to digit_1989_best_model.txt')

        print('\n[Epoch {}] loss={:.6f} train_acc={:.4f} test_acc={:.4f} best_test_acc={:.4f}\n'.format(
            epoch + 1, avg_loss, train_acc, test_acc, best_test_acc
        ))


# ----------------------------
# Weight save/load (simple text)
# ----------------------------
def save_model(model, filename):
    with open(filename, 'w') as f:
        def write_val(v):
            f.write(repr(v) + '\n')

        for oc in range(model.conv1.out_channels):
            for ic in range(model.conv1.in_channels):
                for i in range(model.conv1.kernel_size):
                    for j in range(model.conv1.kernel_size):
                        write_val(model.conv1.W[oc][ic][i][j])
            write_val(model.conv1.b[oc])

        for ch in range(len(model.sub1.a)):
            write_val(model.sub1.a[ch])
            write_val(model.sub1.b[ch])

        for oc in range(model.conv2.out_channels):
            for ic in range(model.conv2.in_channels):
                for i in range(model.conv2.kernel_size):
                    for j in range(model.conv2.kernel_size):
                        write_val(model.conv2.W[oc][ic][i][j])
            write_val(model.conv2.b[oc])

        for ch in range(len(model.sub2.a)):
            write_val(model.sub2.a[ch])
            write_val(model.sub2.b[ch])

        for o in range(model.fc1.out_size):
            for i in range(model.fc1.in_size):
                write_val(model.fc1.W[o][i])
            write_val(model.fc1.b[o])

        for o in range(model.fc2.out_size):
            for i in range(model.fc2.in_size):
                write_val(model.fc2.W[o][i])
            write_val(model.fc2.b[o])


def load_model(model, filename):
    with open(filename, 'r') as f:
        vals = [float(line.strip()) for line in f]

    p = 0
    def read_val():
        nonlocal p
        v = vals[p]
        p += 1
        return v

    for oc in range(model.conv1.out_channels):
        for ic in range(model.conv1.in_channels):
            for i in range(model.conv1.kernel_size):
                for j in range(model.conv1.kernel_size):
                    model.conv1.W[oc][ic][i][j] = read_val()
        model.conv1.b[oc] = read_val()

    for ch in range(len(model.sub1.a)):
        model.sub1.a[ch] = read_val()
        model.sub1.b[ch] = read_val()

    for oc in range(model.conv2.out_channels):
        for ic in range(model.conv2.in_channels):
            for i in range(model.conv2.kernel_size):
                for j in range(model.conv2.kernel_size):
                    model.conv2.W[oc][ic][i][j] = read_val()
        model.conv2.b[oc] = read_val()

    for ch in range(len(model.sub2.a)):
        model.sub2.a[ch] = read_val()
        model.sub2.b[ch] = read_val()

    for o in range(model.fc1.out_size):
        for i in range(model.fc1.in_size):
            model.fc1.W[o][i] = read_val()
        model.fc1.b[o] = read_val()

    for o in range(model.fc2.out_size):
        for i in range(model.fc2.in_size):
            model.fc2.W[o][i] = read_val()
        model.fc2.b[o] = read_val()


# ----------------------------
# Main demo
# ----------------------------
def main():
    random.seed(1234)

    print('Loading MNIST...')
    train_images = load_mnist_images('data/train-images-idx3-ubyte.gz')
    train_labels = load_mnist_labels('data/train-labels-idx1-ubyte.gz')
    test_images = load_mnist_images('data/t10k-images-idx3-ubyte.gz')
    test_labels = load_mnist_labels('data/t10k-labels-idx1-ubyte.gz')

    # Start with smaller subsets while debugging.
    train_limit = 60000
    test_limit = 10000

    print('Preprocessing train set...')
    X_train = preprocess_dataset(train_images, limit=train_limit)
    Y_train = train_labels[:train_limit]

    print('Preprocessing test set...')
    X_test = preprocess_dataset(test_images, limit=test_limit)
    Y_test = test_labels[:test_limit]

    model = LeCun1989StyleNet()

    train(
        model,
        X_train, Y_train,
        X_test, Y_test,
        epochs=24,
        lr=0.003,
        train_limit=train_limit,
        eval_train_limit=2000,
        eval_test_limit=test_limit
    )

    final_acc = evaluate(model, X_test, Y_test, limit=test_limit)
    print('Final test accuracy:', final_acc)

    M = confusion_matrix(model, X_test, Y_test, limit=test_limit)
    print_confusion_matrix(M)

    save_model(model, 'digit_1989_model.txt')
    print('Saved model to digit_1989_model.txt')


if __name__ == '__main__':
    main()
