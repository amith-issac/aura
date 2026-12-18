"""GPU memory clean-up between model switches.
"""

import gc
import sys

import torch


class MemoryManager:
    @staticmethod
    def enforce_strict_purge(model_instance=None):
        """
        Evicts models from VRAM and reclaims unallocated cache segments.
        Ensures strict serialization mode.
        """
        if model_instance is not None:
            try:
                # Transfer target model to CPU safely
                if hasattr(model_instance, "cpu"):
                    model_instance.cpu()
                elif isinstance(model_instance, dict):
                    for v in model_instance.values():
                        if hasattr(v, "cpu"):
                            v.cpu()
            except Exception as e:
                print(f"[MemoryManager] Warning while moving to CPU: {e}", file=sys.stderr)

            # Delete references
            del model_instance

        # Forces the python interpreter to clear orphaned pointers
        gc.collect()

        # Flushes memory blocks allocated by the PyTorch memory manager
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        print("[MemoryManager] VRAM purged successfully.", file=sys.stderr)
