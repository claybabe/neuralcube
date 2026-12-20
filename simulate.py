# 2026 - copyright - all rights reserved - clayton thomas baber

import asyncio
import pygame
import threading
import sys
import os
import numpy as np
from cube import Cube
from model import RubikDistancePredictor, RubikEnsemble, load_eval_model
from torch import tensor, argsort, float32, cuda
from tkinter import Tk, filedialog
from collections import defaultdict

import torch
from geode import load_geode_model


def is_geode_checkpoint(path):
  if os.path.exists(os.path.join(os.path.dirname(path), "training_plan.json")):
    return True
  ckpt = torch.load(path, map_location="cpu", weights_only=False)
  sd = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else {}
  return "network.trunk.0.weight" in sd


class GeodeEvalAdapter:
  """Adapts GeodePredictor (B, 21) probs to simulate.py's scalar EV contract."""

  def __init__(self, ckpt_path, device):
    self.device = device
    self.model = load_geode_model(ckpt_path, device=device)

  @torch.no_grad()
  def __call__(self, x):
    x = x.to(self.device)
    if x.dtype == torch.uint8 or x.size(-1) == 54:
      states_u8 = x.to(torch.uint8)
    else:
      # Handles (324,), (54, 6), (B, 324), or (B, 54, 6) in 0/1 or -1/+1;
      # converting via argmax -> color * 9 works for both onehot & orthogonal GEODE models.
      if x.dim() == 1 or (x.dim() == 2 and x.shape == (54, 6)):
        x = x.unsqueeze(0)
      colors = x.reshape(x.size(0), 54, 6).argmax(dim=-1)
      states_u8 = (colors * 9).to(torch.uint8)

    probs = self.model(states_u8)  # (B, 21), 48-fold O_h averaged
    evs = (probs * self.model.eval_distances).sum(dim=-1)
    return evs.cpu()


class UnifiedEnsemble:
  """Drop-in replacement for RubikEnsemble supporting GEODE, legacy, or mixed runs."""

  def __init__(self, model_paths, device):
    self.entries = []
    legacy_paths = []
    for path in model_paths:
      if is_geode_checkpoint(path):
        print(f"[Ensemble] Loading GEODE model: {os.path.basename(path)}")
        self.entries.append((1.0, GeodeEvalAdapter(path, device=device)))
      else:
        legacy_paths.append(path)
    if legacy_paths:
      print(f"[Ensemble] Loading {len(legacy_paths)} legacy model(s)")
      self.entries.append((float(len(legacy_paths)), RubikEnsemble(legacy_paths, device=device)))

  @torch.no_grad()
  def __call__(self, x):
    total_w = sum(w for w, _ in self.entries)
    acc = None
    for w, m in self.entries:
      out = m(x).detach().cpu().reshape(-1)
      acc = out * w if acc is None else acc + out * w
    return acc / total_w


def make_random_endpoints(count=64, depth=10, seed=42):
  """Fallback scrambles so GEODE checkpoints don't need train_endpoints.dat."""
  rng = np.random.default_rng(seed)
  actions = np.array(Cube.actions, dtype=np.int64)
  endpoints = []
  for _ in range(count):
    s = np.arange(54, dtype=np.uint8)
    prev_face = -1
    for _ in range(depth):
      choices = [a for a in range(18) if (a // 3) != prev_face]
      a = choices[int(rng.integers(0, len(choices)))]
      prev_face = a // 3
      s = s[actions[a]]
    endpoints.append(s)
  return endpoints

def pygame_loop(queue, stop_event):
  global ENDPOINTS, ENDPOINT, model
  pygame.init()
  clock = pygame.time.Clock()
  my_font = pygame.font.SysFont('freesans', 48)

  display_info = pygame.display.Info()
  screen_width = display_info.current_w
  screen_height = display_info.current_h

  window_width = int(screen_width) // 3
  window_height = int(screen_height) // 3

  screen = pygame.display.set_mode((window_width, window_height))
  pygame.display.set_caption("Neural Cube")

  try:
    image_path = resource_path("assets/neuralcube.png")
    original_image = pygame.image.load(image_path)
  except pygame.error as e:
    print(f"Error loading image: {e}")
    print(f"Image path: {image_path}")
    raise SystemExit(f"Could not load image: {e}")

  running = True
  solving = False
  stepping = False
  maxxing = 0

  while running:
    for event in pygame.event.get():
      if event.type == pygame.QUIT:
        running = False
        stop_event.set()
      if event.type == pygame.KEYDOWN:
        if event.key == pygame.K_ESCAPE:
          running = False
          stop_event.set()
        if event.key == pygame.K_q:
          neuralcube.act(0)
        if event.key == pygame.K_a:
          neuralcube.act(1)
        if event.key == pygame.K_z:
          neuralcube.act(2)
        if event.key == pygame.K_w:
          neuralcube.act(3)
        if event.key == pygame.K_s:
          neuralcube.act(4)
        if event.key == pygame.K_x:
          neuralcube.act(5)
        if event.key == pygame.K_e:
          neuralcube.act(6)
        if event.key == pygame.K_d:
          neuralcube.act(7)
        if event.key == pygame.K_c:
          neuralcube.act(8)
        if event.key == pygame.K_r:
          neuralcube.act(9)
        if event.key == pygame.K_f:
          neuralcube.act(10)
        if event.key == pygame.K_v:
          neuralcube.act(11)
        if event.key == pygame.K_t:
          neuralcube.act(12)
        if event.key == pygame.K_g:
          neuralcube.act(13)
        if event.key == pygame.K_b:
          neuralcube.act(14)
        if event.key == pygame.K_y:
          neuralcube.act(15)
        if event.key == pygame.K_h:
          neuralcube.act(16)
        if event.key == pygame.K_n:
          neuralcube.act(17)

        if event.key == pygame.K_u:
          neuralcube.rotate(1)
        if event.key == pygame.K_j:
          neuralcube.rotate(3)
        if event.key == pygame.K_i:
          neuralcube.rotate(4)
        if event.key == pygame.K_k:
          neuralcube.rotate(6)
        if event.key == pygame.K_o:
          neuralcube.rotate(7)
        if event.key == pygame.K_l:
          neuralcube.rotate(9)

        if event.key == pygame.K_1:
          maxxing = 1
        if event.key == pygame.K_HOME:
          neuralcube.reset()
          solving = False

        if event.key == pygame.K_END:
          neuralcube.history = defaultdict(int)
          solving = False

        if event.key == pygame.K_KP_ENTER or event.key == pygame.K_RETURN:
          if not neuralcube.isSolved():
            solving = True

        if event.key == pygame.K_PERIOD:
          if not neuralcube.isSolved():
            stepping = True

        if event.key == pygame.K_2:
          neuralcube.reset()
          neuralcube.history = defaultdict(int)
          neuralcube.setState(ENDPOINTS[ENDPOINT])

        if event.key == pygame.K_3:
          ENDPOINT += 1
          if ENDPOINT >= len(ENDPOINTS):
            ENDPOINT = 0
          neuralcube.reset()
          neuralcube.history = defaultdict(int)
          neuralcube.setState(ENDPOINTS[ENDPOINT])

    if solving or stepping:
      stepping = False

      state = neuralcube.getState()
      probe = tensor(neuralcube.getProbe(), dtype=float32)
      predictions = model(probe).squeeze()
      choices = argsort(predictions)
      choice = neuralcube.history[state]

      if choice < 18:
        action = int(choices[choice])
        neuralcube.act(action)
        neuralcube.history[state] += 1
      else:
        solving = False
        neuralcube.history = defaultdict(int)

      if neuralcube.isSolved():
        solving = False
        neuralcube.history = defaultdict(int)

    if maxxing > 0:
      maxxing -= 1
      state = neuralcube.getState()
      probe = tensor(neuralcube.getProbe(), dtype=float32)
      predictions = model(probe).squeeze()
      choices = argsort(predictions)
      action = int(choices[-1])
      neuralcube.act(action)

    result = neuralcube.toOneHot()
    result = tensor(result, dtype=float32)
    result = model(result).detach().squeeze()
    result = str(float(result))

    image = pygame.Surface.copy(original_image)
    pixel_array = pygame.PixelArray(image)
    lookup = neuralcube.toColorHot(L=248)

    for sticker, chroma in enumerate(range(10, 64)):
      color_to_replace = (chroma, chroma, chroma)
      new_color = lookup[sticker]
      pixel_array.replace(color_to_replace, new_color)
    pixel_array.close()

    image = pygame.transform.scale(image, (window_width, window_height))
    image_rect = image.get_rect(center=(window_width // 2, window_height // 2))

    text_surface = my_font.render(result, True, (0, 0, 0))

    screen.blit(image, image_rect)
    screen.blit(text_surface, (25, window_height - 115))

    pygame.display.flip()
    clock.tick(30)
  pygame.quit()


async def main():
  queue = asyncio.Queue()
  stop_event = asyncio.Event()

  pygame_thread = threading.Thread(target=pygame_loop, args=(queue, stop_event))
  pygame_thread.start()
  pygame_thread.join()
  print("finished")


def resource_path(relative_path):
  """Get absolute path to resource, works for dev and for PyInstaller."""
  try:
    base_path = sys._MEIPASS
  except Exception:
    base_path = os.path.abspath(".")

  return os.path.join(base_path, relative_path)


if __name__ == "__main__":
  root = Tk()
  root.withdraw()
  root.attributes("-topmost", True)

  eval_device = "cuda" if cuda.is_available() else "cpu"
  model_paths = []
  all_endpoints_lists = []

  num_models = int(input("number of models? "))
  for i in range(num_models):
    selected_file = filedialog.askopenfilename(
        initialdir="checkpoints",
        title=f"Select Model File {i + 1} of {num_models} (.ckpt or .pt)",
        filetypes=[
            ("Model Checkpoint or Shrunk", "*.ckpt *.pt"),
            ("Lightning Checkpoints", "*.ckpt"),
            ("Shrunk PyTorch Models", "*.pt"),
            ("All Files", "*.*")
        ]
    )

    if not selected_file:
      print(f"No file selected for model {i + 1}. Skipping.")
      continue

    model_paths.append(selected_file)
    run_dir = os.path.dirname(selected_file)

    # Load Endpoints (.dat binary memmap produced by dataset.py)
    endpoints_path = os.path.join(run_dir, "train_endpoints.dat")
    if os.path.exists(endpoints_path):
      file_size = os.path.getsize(endpoints_path)
      num_endpoints = file_size // 54
      run_endpoints = np.memmap(endpoints_path, dtype='uint8', mode='r', shape=(num_endpoints, 54))
      all_endpoints_lists.append(np.array(run_endpoints))
    else:
      print(f"Warning: 'train_endpoints.dat' not found in {run_dir}")

  if not model_paths:
    raise FileNotFoundError("No model files selected.")

  if not all_endpoints_lists:
    print("No train_endpoints.dat found — generating 64 random 20-move scrambles.")
    all_endpoints_lists.append(make_random_endpoints())

  # Interleave endpoints across models
  max_len = max(len(ep) for ep in all_endpoints_lists)
  interleaved_endpoints = []
  for idx in range(max_len):
    for ep_list in all_endpoints_lists:
      if idx < len(ep_list):
        interleaved_endpoints.append(ep_list[idx])

  ENDPOINTS = interleaved_endpoints
  ENDPOINT = 0

  neuralcube = Cube()
  neuralcube.history = defaultdict(int)
  neuralcube.setState(ENDPOINTS[ENDPOINT])

  model = UnifiedEnsemble(model_paths, device=eval_device)

  try:
    asyncio.run(main())
  except KeyboardInterrupt:
    print("Exiting due to keyboard interrupt.")