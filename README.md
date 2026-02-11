# **The Pentester's Guide to Adversarial ML**
*Tensor Manipulation for Exploit Developers*

## **Core Concept: The Attack Pipeline**

```python
Tensor (image) → Tensor (noise) → Tensor (perturbed image) → Tensor (model output) → Gradient optimization → Evasion success
```

**Everything stays in tensorland until you need a human-readable label at the very end.**

Tensors are **GPU-addressable exploit payloads** with shape metadata. In adversarial ML, you're not "hacking"—you're **optimizing a noise buffer** using gradient descent. The tensor is your payload container.

---

## **Part 1: Tensor Fundamentals**

### **What Tensors Actually Are**
- **Memory buffers with shape metadata** (like packet structures)
- **Mutable payloads that remember their history** (gradient tracking)
- **N-dimensional arrays** optimized for parallel operations

**Shape = Buffer Structure:**
```python
image = torch.randn(1, 3, 224, 224)
# (batch_size=1, channels=RGB, height, width) = 1 image, 3 color channels, 224x224px
```

### **The 5 Critical Operations**

| Operation | Purpose | Pentest Analogy |
|-----------|---------|-----------------|
| **`.cuda()`** | Move to GPU | Switching to kernel mode (faster execution) |
| **`.requires_grad=True`** | Enable gradient tracking | Setting breakpoints to trace execution flow |
| **`loss.backward()`** | Calculate gradients | Analyzing crash reports to find vulnerable bytes |
| **`optimizer.step()`** | Update payload | Refining exploit based on crash analysis |
| **`.clamp()`** | Constrain values | Ensuring payload stays valid (no bad chars) |

### **The Setup Pattern**
```python
import torch
import torch.nn.functional as F

# Allocate exploit buffer
delta = torch.zeros(1, 3, 224, 224, requires_grad=True).cuda()

# The target binary
model = target_model.eval().cuda()
for param in model.parameters():
    param.requires_grad = False  # Freeze target (we're not training it)
```

---

## **Part 2: White-Box Attacks (Gradient-Based)**

### **The Exploit Loop Structure**
```python
# REAL INPUT (victim file)
clean_image = load_image("cat.jpg").cuda()  
true_label = torch.tensor([283])  # Ground truth: Persian cat

# THE PAYLOAD
delta = torch.zeros_like(clean_image, requires_grad=True)
optimizer = torch.optim.Adam([delta], lr=0.01)
epsilon = 0.03  # L-infinity bound (imperceptibility threshold)

for step in range(100):
    # Apply payload
    adv_image = torch.clamp(clean_image + delta, 0, 1)
    output = model(adv_image)
    
    # Calculate loss: Maximize error on true class
    loss = F.cross_entropy(output, true_label)
    
    # Backprop to payload (not model)
    optimizer.zero_grad()
    loss.backward()  # Gradients flow to delta only
    optimizer.step()
    
    # Clamp to keep stealth
    delta.data = torch.clamp(delta.data, -epsilon, epsilon)
    
    # Check success
    if output.argmax() != true_label:
        print(f"[+] Evasion achieved: {true_label.item()} → {output.argmax().item()}")
        break
```

### **Gradient = Sensitivity Map**
The gradient tensor (`delta.grad`) has the same shape as your image (3×224×224). Each value tells you:
> *"If I increase this pixel slightly, how much does the model's error change?"*

**Direction Matters:**
- **Positive gradient:** Increasing pixel increases loss → **Add** to delta
- **Negative gradient:** Increasing pixel decreases loss → **Subtract** from delta
- **Zero gradient:** Pixel doesn't affect prediction → **Ignore**

**Pentest Translation:** Instead of fuzzing 150,000 bytes randomly, the gradient tells you exactly which 500 bytes to flip and whether to increment or decrement them.

---

## **Part 3: Black-Box Attacks (Query-Only)**

When you don't have gradient access (API-only, remote model), use **geometry instead of gradients**.

### **A. Score-Based (Confidence Scores Available)**

**Untargeted:** Decrease correct class score until flip.
```python
while current_label == starting_label:
    candidate = random_mask()
    output = model(img + current_mask + candidate)
    new_score = output[0, starting_label]  # Current class confidence
    
    if new_score < best_score:  # DOWN = GOOD
        current_mask += candidate
        best_score = new_score
```

**Targeted:** Increase target class score (precision strike).
```python
target = labels.index('robin')
while current_label != target:
    candidate = random_mask()
    output = model(img + current_mask + candidate)
    new_score = output[0, target]
    
    if new_score > best_score:  # UP = GOOD
        current_mask += candidate
        best_score = new_score
```

### **B. Hard-Label Only (HopSkipJump Protocol)**

When the API only returns the class name (no confidence scores):

**Phase 1: Find Foothold**
Generate random noise until classification changes.
```python
while model(img + noise).argmax() == original_pred:
    noise = torch.empty_like(img).uniform_(-2, 2)
```

**Phase 2: Binary Search for Boundary**
Find the exact point where the decision flips.
```python
low, high = 0.0, 1.0
while (high - low) > threshold:
    mid = (low + high) / 2
    interpolated = (1 - mid) * img + mid * x_adv
    
    if model(interpolated).argmax() == original_pred:
        low = mid
    else:
        high = mid
```

**Phase 3: Estimate Gradient Direction**
Sample random directions around the boundary to map the decision surface geometry.
```python
# Sample sphere around boundary point
direction = torch.randn_like(boundary)
direction = direction / direction.norm() * epsilon

if model(boundary + direction).argmax() != original_pred:
    # Direction points deeper into adversarial space
    gradient_estimate += direction
```

**Phase 4: Update & Iterate**
Move perpendicular to boundary toward deeper adversarial territory, then repeat Phase 2.

---

## **Part 4: Targeted vs. Untargeted Operations**

| Mode | Objective | Score Logic | Difficulty |
|------|-----------|-------------|------------|
| **Untargeted** | Escape current class | Minimize `output[true_class]` | Low (any exit is win) |
| **Targeted** | Reach specific class | Maximize `output[target_class]` | High (must find specific basin) |

**Targeted Attack Pitfall:**
If you update the label check before accepting the mask, you may exit the loop with a mask that doesn't actually contain the winning perturbation.

**Correct Pattern:**
```python
current_label = output.argmax().item()  # Always update
if new_score > best_score:
    current_mask += candidate  # Only commit if score improves
```

---

## **Part 5: Debugging & Validation**

### **Common Bugs**

| Bug | Symptom | Fix |
|-----|---------|-----|
| **Stale Output** | `model(img + mask)` returns original class after loop exit | Re-verify after loop: `assert model(img + mask).argmax() == target` |
| **Gradient Leakage** | Memory explosion, slow execution | Wrap inference in `with torch.no_grad():` for black-box queries |
| **Normalization Confusion** | Images display as gray/static | Unnormalize before visualization: reverse `(x - mean) / std` |
| **Device Mismatch** | Silent failures, shape errors | Ensure all tensors are `.cuda()` or `.cpu()` consistently |

### **Verification Checkpoints**
```python
# 1. Gradient flow check
print(f"Delta requires_grad: {delta.requires_grad}")  # Must be True
print(f"Gradients exist: {delta.grad is not None}")   # True after backward()

# 2. Perturbation magnitude
print(f"Max perturbation: {delta.abs().max():.4f}")   # Should grow from 0 to epsilon

# 3. Prediction tracking
print(f"Original: {original_pred} | Current: {current_pred} | Target: {target}")
```

### **Visualization Protocol**
Attacks happen in normalized space (mean~0), but PIL needs [0,1]:
```python
# Unnormalize (ImageNet stats)
mean = torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1)
std = torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1)
unnormalized = adv_tensor * std + mean
unnormalized = torch.clamp(unnormalized, 0, 1)

# Convert to PIL
pil_img = transforms.functional.to_pil_image(unnormalized[0])
```

---

## **Part 6: Quick Reference**

### **Tensor Shapes Cheat Sheet**
```
Input Image:       [1, 3, 224, 224]  (Batch, Channel, Height, Width)
Noise/Mask:        [1, 3, 224, 224]  (Same as input)
Model Output:      [1, 1000]         (Batch, Classes - logits)
Gradient:          [1, 3, 224, 224]  (Same as input - sensitivity map)
Prediction Index:  scalar/tensor([1]) (Argmax of output)
```

### **Attack Parameters**
- **Epsilon (ε):** Maximum perturbation per pixel (typically 0.03-0.05 in normalized space ≈ 8-13/255)
- **Steps:** Iterations for white-box (50-1000), queries for black-box (1000-10000+)
- **Learning Rate:** Step size for gradient updates (0.001-0.01 for Adam)

### **One-Liner Patterns**
```python
# Check if adversarial
is_adv = model(img + delta).argmax() != true_label

# Calculate stealth metrics
l_inf = delta.abs().max().item()  # Max pixel change
l_2 = delta.norm().item()         # Euclidean distance

# Ensure valid pixels
adv = torch.clamp(img + delta, 0, 1)
```

---

## **Key Takeaways**

1. **Tensors are exploit buffers:** They hold your payload and remember how to optimize it
2. **Gradients are cheat codes:** They replace random fuzzing with precise byte-flipping instructions
3. **Black-box is topology by feel:** When you can't see gradients, use binary search to map the decision boundary
4. **Stealth is mandatory:** Clamp perturbations to stay within epsilon bounds—imperceptible noise is still noise

*You're not becoming a data scientist. You're becoming an exploit developer who uses gradient descent instead of ROP chains.*
