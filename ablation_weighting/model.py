import torch
import torch.nn.functional as F
from models.model_mask import GrainSarcasmModel
from ablation_weighting.selectors import UniformSelector, StaticSelector, NoNoiseSelector

VARIANTS = ('uniform', 'static', 'dynamic', 'gumbel')


def capture_weights(module, inputs, output):
    module.last_weights = output.detach()


class WeightingModel(GrainSarcasmModel):
    def __init__(self, *args, weighting_mode='gumbel', **kwargs):
        if weighting_mode not in VARIANTS:
            raise ValueError(f'Unknown weighting_mode: {weighting_mode}')
        # Always initialize the identical full model first, for paired seed comparisons.
        super().__init__(*args, **kwargs)
        self.weighting_mode = weighting_mode
        for stack in (self.text_image_stack, self.image_text_stack):
            for block in stack.blocks:
                original = block.cross.selector
                if weighting_mode == 'uniform':
                    block.cross.selector = UniformSelector()
                elif weighting_mode == 'static':
                    block.cross.selector = StaticSelector(len(block.cross.levels))
                elif weighting_mode == 'dynamic':
                    block.cross.selector = NoNoiseSelector(original)
                # gumbel retains the original selector and its exact sampling behavior.
                block.cross.selector.register_forward_hook(capture_weights)

    def routing_weights(self):
        """[batch, direction, layer, scale]; unavailable scales are padded with zeros."""
        return torch.stack([torch.stack([
            F.pad(block.cross.selector.last_weights, (0, 4-len(block.cross.levels)))
            for block in stack.blocks], dim=1)
            for stack in (self.text_image_stack, self.image_text_stack)], dim=1)
